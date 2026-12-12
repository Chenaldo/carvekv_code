"""Fair single-GPU systems comparison for MLA-native cache methods."""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch

from experiments.decision_grade.common import (
    JsonlStore,
    RuntimeTracker,
    atomic_write_json,
    collect_environment,
    load_local_model,
    record_failure,
    seed_everything,
    set_hf_endpoint,
    write_or_validate_manifest,
)
from experiments.decision_grade.model_adapter import (
    assert_matched_budget,
    configure_method,
    target_cache_entries,
)
from experiments.decision_grade.statistics import describe
from experiments.paper_tables_routed import _lazy_prefill_causal_mask


SUMMARY_METRICS = (
    "prefill_gpu_seconds",
    "ttft_gpu_seconds",
    "ttft_wall_seconds",
    "decode_gpu_seconds",
    "decode_wall_seconds",
    "decode_tokens_per_second",
    "end_to_end_gpu_seconds",
    "end_to_end_wall_seconds",
    "prefill_peak_allocated_bytes",
    "prefill_incremental_peak_bytes",
    "trajectory_peak_allocated_bytes",
    "trajectory_incremental_peak_bytes",
    "physical_cache_bytes",
)


@dataclass(frozen=True)
class FairSystemProtocol:
    context_lengths: tuple[int, ...] = (8192, 16384, 32768)
    methods: tuple[str, ...] = (
        "effective_support_routed",
        "snapkv_mla_adapted",
    )
    retained_ratio: float = 0.60
    generation_tokens: int = 512
    warmups: int = 5
    repetitions: int = 30
    score_queries: int = 512

    @property
    def expected_records(self) -> int:
        return len(self.context_lengths) * len(self.methods) * self.repetitions


def method_order(methods: tuple[str, ...], repetition: int, seed: int) -> tuple[str, ...]:
    ordered = list(methods)
    random.Random(seed + repetition * 1009).shuffle(ordered)
    return tuple(ordered)


def manifest_protocol(
    protocol: FairSystemProtocol, gpu_uuid: str | None
) -> dict:
    return {**asdict(protocol), "gpu_uuid": gpu_uuid}


def _record_key(row: dict) -> tuple[int, int, str]:
    return int(row["context_length"]), int(row["repetition"]), row["method"]


def validate_grid(records: list[dict], protocol: FairSystemProtocol) -> int:
    expected = {
        (context_length, repetition, method)
        for context_length in protocol.context_lengths
        for repetition in range(protocol.repetitions)
        for method in protocol.methods
    }
    observed = [_record_key(row) for row in records]
    if len(observed) != len(set(observed)):
        raise RuntimeError("duplicate fair-system benchmark keys")
    missing = expected - set(observed)
    extra = set(observed) - expected
    if missing or extra:
        raise RuntimeError(
            f"incomplete fair-system benchmark grid: "
            f"missing={len(missing)}, extra={len(extra)}"
        )
    return len(expected)


def validate_paired_physical_bytes(
    records: list[dict], protocol: FairSystemProtocol
) -> None:
    groups: dict[tuple[int, int], dict[str, int]] = {}
    for row in records:
        key = int(row["context_length"]), int(row["repetition"])
        groups.setdefault(key, {})[row["method"]] = int(row["physical_cache_bytes"])
    for key, values in groups.items():
        if all(method in values for method in protocol.methods):
            paired = {values[method] for method in protocol.methods}
            if len(paired) != 1:
                raise RuntimeError(
                    f"physical cache bytes differ for context/repetition {key}: {values}"
                )


def cache_bytes(cache) -> int:
    if hasattr(cache, "key_cache"):
        tensors = (*cache.key_cache, *cache.value_cache)
    else:
        tensors = tuple(tensor for layer in cache for tensor in layer[:2])
    return sum(tensor.numel() * tensor.element_size() for tensor in tensors)


@contextmanager
def final_token_logits_only(model):
    """Avoid materializing prompt-wide vocabulary logits during generation."""
    def keep_final_hidden(_module, args):
        return (args[0][:, -1:, :], *args[1:])

    handle = model.lm_head.register_forward_pre_hook(keep_final_hidden)
    try:
        yield
    finally:
        handle.remove()


def latency_metrics(
    *,
    ttft_gpu_seconds: float,
    ttft_wall_seconds: float,
    decode_gpu_seconds: float,
    decode_wall_seconds: float,
    generation_tokens: int,
) -> dict:
    decode_tokens = generation_tokens - 1
    if decode_tokens < 1:
        raise ValueError("generation_tokens must be at least two")
    return {
        "ttft_gpu_seconds": ttft_gpu_seconds,
        "ttft_wall_seconds": ttft_wall_seconds,
        "decode_measured_tokens": decode_tokens,
        "decode_gpu_seconds": decode_gpu_seconds,
        "decode_wall_seconds": decode_wall_seconds,
        "decode_tokens_per_second": decode_tokens / decode_gpu_seconds,
        "end_to_end_gpu_seconds": ttft_gpu_seconds + decode_gpu_seconds,
        "end_to_end_wall_seconds": ttft_wall_seconds + decode_wall_seconds,
    }


def prepare_generation_inputs(model, input_ids, past_key_values):
    attention_mask = torch.ones_like(input_ids, dtype=torch.long)
    return model.prepare_inputs_for_generation(
        input_ids,
        past_key_values=past_key_values,
        attention_mask=attention_mask,
        use_cache=True,
    )


def measure_fixed_generation(model, input_ids, generation_tokens: int) -> dict:
    """Measure one exact-length greedy trajectory; TTFT includes first-token selection."""
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    baseline_allocated = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()

    ttft_start = torch.cuda.Event(enable_timing=True)
    prefill_start = torch.cuda.Event(enable_timing=True)
    prefill_end = torch.cuda.Event(enable_timing=True)
    ttft_end = torch.cuda.Event(enable_timing=True)
    ttft_wall_start = time.perf_counter()
    ttft_start.record()
    prepared = prepare_generation_inputs(model, input_ids, past_key_values=None)
    prefill_start.record()
    with _lazy_prefill_causal_mask(model), final_token_logits_only(model):
        with torch.inference_mode():
            output = model(**prepared)
            prefill_end.record()
            next_token = output.logits[:, -1:].argmax(-1)
            ttft_end.record()
        torch.cuda.synchronize()
        ttft_wall_seconds = time.perf_counter() - ttft_wall_start
        prefill_gpu_seconds = prefill_start.elapsed_time(prefill_end) / 1000.0
        ttft_gpu_seconds = ttft_start.elapsed_time(ttft_end) / 1000.0
        prefill_peak = torch.cuda.max_memory_allocated()
        physical_bytes = cache_bytes(output.past_key_values)
        prefill_stats = model.get_last_eviction_stats()

        generated = torch.cat([input_ids, next_token], dim=1)
        past_key_values = output.past_key_values
        decode_start = torch.cuda.Event(enable_timing=True)
        decode_end = torch.cuda.Event(enable_timing=True)
        decode_wall_start = time.perf_counter()
        decode_start.record()
        with torch.inference_mode():
            for _ in range(generation_tokens - 1):
                prepared = prepare_generation_inputs(
                    model, generated, past_key_values=past_key_values
                )
                output = model(**prepared)
                past_key_values = output.past_key_values
                next_token = output.logits[:, -1:].argmax(-1)
                generated = torch.cat([generated, next_token], dim=1)
        decode_end.record()
        torch.cuda.synchronize()

    decode_gpu_seconds = decode_start.elapsed_time(decode_end) / 1000.0
    decode_wall_seconds = time.perf_counter() - decode_wall_start
    trajectory_peak = torch.cuda.max_memory_allocated()
    return {
        "prefill_gpu_seconds": prefill_gpu_seconds,
        **latency_metrics(
            ttft_gpu_seconds=ttft_gpu_seconds,
            ttft_wall_seconds=ttft_wall_seconds,
            decode_gpu_seconds=decode_gpu_seconds,
            decode_wall_seconds=decode_wall_seconds,
            generation_tokens=generation_tokens,
        ),
        "resident_allocated_bytes": baseline_allocated,
        "prefill_peak_allocated_bytes": prefill_peak,
        "prefill_incremental_peak_bytes": max(0, prefill_peak - baseline_allocated),
        "trajectory_peak_allocated_bytes": trajectory_peak,
        "trajectory_incremental_peak_bytes": max(
            0, trajectory_peak - baseline_allocated
        ),
        "physical_cache_bytes": physical_bytes,
        "prefill_stats": prefill_stats,
    }


def summarize(
    output_dir: str | Path,
    records: list[dict],
    protocol: FairSystemProtocol,
    *,
    seed: int,
) -> None:
    validate_paired_physical_bytes(records, protocol)
    rows = []
    for method_index, method in enumerate(protocol.methods):
        for context_index, context_length in enumerate(protocol.context_lengths):
            group = [
                row
                for row in records
                if row["method"] == method
                and int(row["context_length"]) == context_length
            ]
            if not group:
                continue
            for metric_index, metric in enumerate(SUMMARY_METRICS):
                rows.append({
                    "method": method,
                    "context_length": context_length,
                    "metric": metric,
                    "comparison": "absolute",
                    **describe(
                        [row[metric] for row in group],
                        seed=seed + method_index * 1000 + context_index * 100 + metric_index,
                    ),
                })

    lookup = {
        (int(row["context_length"]), int(row["repetition"]), row["method"]): row
        for row in records
    }
    carvekv = "effective_support_routed"
    if carvekv in protocol.methods:
        for baseline_index, baseline in enumerate(protocol.methods):
            if baseline == carvekv:
                continue
            for context_index, context_length in enumerate(protocol.context_lengths):
                repetitions = sorted({
                    int(row["repetition"])
                    for row in records
                    if int(row["context_length"]) == context_length
                    and (context_length, int(row["repetition"]), carvekv) in lookup
                    and (context_length, int(row["repetition"]), baseline) in lookup
                })
                for metric_index, metric in enumerate(SUMMARY_METRICS):
                    differences = [
                        lookup[(context_length, repetition, carvekv)][metric]
                        - lookup[(context_length, repetition, baseline)][metric]
                        for repetition in repetitions
                    ]
                    if differences:
                        rows.append({
                            "method": carvekv,
                            "context_length": context_length,
                            "metric": metric,
                            "comparison": f"paired_carvekv_minus_{baseline}",
                            **describe(
                                differences,
                                seed=(seed + 10000 + baseline_index * 1000
                                      + context_index * 100 + metric_index),
                            ),
                        })

    destination = Path(output_dir)
    atomic_write_json(
        destination / "summary.json",
        {"protocol": asdict(protocol), "rows": rows},
    )
    if rows:
        with (destination / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)


def _validate_single_gpu() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the fair systems comparison")
    if torch.cuda.device_count() != 1:
        raise RuntimeError(
            "exactly one visible GPU is required; set CUDA_VISIBLE_DEVICES"
        )


def _completed_keys(records: list[dict]) -> set[tuple[int, int, str]]:
    return {_record_key(row) for row in records}


def run(args: argparse.Namespace) -> int:
    protocol = FairSystemProtocol(methods=tuple(args.methods))
    _validate_single_gpu()
    set_hf_endpoint(args.hf_endpoint)
    seed_everything(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    started_at = datetime.now(timezone.utc).isoformat()
    gpu_uuid = getattr(torch.cuda.get_device_properties(0), "uuid", None)
    gpu_uuid = None if gpu_uuid is None else str(gpu_uuid)
    manifest = {
        **collect_environment(args.model_path),
        "parameters": vars(args),
        "protocol": manifest_protocol(protocol, gpu_uuid),
        "measurement": (
            "paired single-GPU CUDA events; exact physical MLA cache bytes; "
            "final-position prefill logits only"
        ),
    }
    manifest["gpu"]["uuid"] = gpu_uuid
    write_or_validate_manifest(
        output_dir / "manifest.json", manifest, resume=args.resume
    )
    store = JsonlStore(
        output_dir / "raw.jsonl",
        key_fields=("context_length", "repetition", "method"),
        resume=args.resume,
    )
    records = store.records()
    completed = _completed_keys(records)
    if len(completed) == protocol.expected_records:
        validate_grid(records, protocol)
        summarize(output_dir, records, protocol, seed=args.seed)
        print(
            f"Fair systems comparison is already complete: "
            f"{len(records)}/{protocol.expected_records} records.",
            flush=True,
        )
        return 0

    model, tokenizer = load_local_model(
        args.model_path, dtype="bf16", device="cuda"
    )
    tracker = RuntimeTracker(
        output_dir / "runtime.json",
        preset="fair_mla_systems",
        expected=protocol.expected_records,
        initial_completed=len(records),
        session_started_monotonic=started,
        run_started_at=started_at,
    )
    snippet = tokenizer.encode(
        "def binary_search(items, target):\n"
        "    # deterministic systems-comparison context\n"
        "    return None\n",
        add_special_tokens=False,
    )

    for context_length in protocol.context_lengths:
        context_keys = {
            (context_length, repetition, method)
            for repetition in range(protocol.repetitions)
            for method in protocol.methods
        }
        if context_keys <= completed:
            continue
        token_ids = (
            snippet * ((context_length + len(snippet) - 1) // len(snippet))
        )[:context_length]
        input_ids = torch.tensor([token_ids], device="cuda")
        target = target_cache_entries(
            context_length, protocol.retained_ratio, protected=20
        )

        for _ in range(protocol.warmups):
            for method in protocol.methods:
                configure_method(
                    model, method, target, score_queries=protocol.score_queries
                )
                try:
                    warmup = measure_fixed_generation(
                        model, input_ids, protocol.generation_tokens
                    )
                    assert_matched_budget(warmup["prefill_stats"], target)
                finally:
                    model.clear_eviction_experiment_state()

        for repetition in range(protocol.repetitions):
            for method in method_order(protocol.methods, repetition, args.seed):
                key = (context_length, repetition, method)
                if key in completed:
                    continue
                metadata = configure_method(
                    model, method, target, score_queries=protocol.score_queries
                )
                try:
                    measurement = measure_fixed_generation(
                        model, input_ids, protocol.generation_tokens
                    )
                    stats = measurement.pop("prefill_stats")
                    assert_matched_budget(stats, target)
                    appended = store.append({
                        "context_length": context_length,
                        "repetition": repetition,
                        "method": method,
                        "generation_tokens": protocol.generation_tokens,
                        "retained_ratio": protocol.retained_ratio,
                        "target_cache_entries": target,
                        "final_cache_lengths": stats["final_cache_lengths"],
                        "method_metadata": metadata,
                        **measurement,
                    })
                except Exception as exc:
                    record_failure(
                        output_dir / "failures.jsonl",
                        key={
                            "context_length": context_length,
                            "repetition": repetition,
                            "method": method,
                        },
                        exc=exc,
                    )
                    raise
                finally:
                    model.clear_eviction_experiment_state()
                if appended:
                    completed.add(key)
                    records = store.records()
                    validate_paired_physical_bytes(records, protocol)
                    runtime = tracker.update(len(records))
                    remaining = runtime["projected_remaining_seconds"]
                    remaining_text = (
                        "unknown" if remaining is None else f"{remaining / 3600:.2f}h"
                    )
                    print(
                        f"Fair systems {len(records)}/{protocol.expected_records}; "
                        f"context={context_length}; method={method}; "
                        f"remaining={remaining_text}",
                        flush=True,
                    )

    records = store.records()
    validate_grid(records, protocol)
    validate_paired_physical_bytes(records, protocol)
    tracker.update(len(records), finished=True)
    summarize(output_dir, records, protocol, seed=args.seed)
    atomic_write_json(
        output_dir / "status.json",
        {
            "complete": True,
            "observed_records": len(records),
            "expected_records": protocol.expected_records,
        },
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default=".")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--hf-endpoint", default=None)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=(
            "effective_support_routed",
            "snapkv_mla_adapted",
            "h2o_mla_adapted",
        ),
        default=["effective_support_routed", "snapkv_mla_adapted"],
    )
    parser.add_argument(
        "--resume", action=argparse.BooleanOptionalAction, default=True
    )
    return parser


if __name__ == "__main__":
    raise SystemExit(run(build_parser().parse_args()))
