"""Matched-byte LongBench compression curves for CarveKV and SnapKV-style MLA."""

from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .common import (
    JsonlStore,
    RuntimeTracker,
    atomic_write_json,
    collect_environment,
    failure_counts,
    load_local_model,
    record_failure,
    seed_everything,
    set_hf_endpoint,
    write_or_validate_manifest,
)
from .datasets import load_longbench_records, middle_truncate, resolve_longbench_manifest
from .longbench_matched_budget import deterministic_generation_kwargs
from .longbench_metrics import score_example
from .model_adapter import assert_matched_budget, configure_method, target_cache_entries
from .protocols import TASKS


CONFIG = Path(__file__).with_name("configs") / "longbench_tasks.json"
COMPRESSED_METHODS = ("effective_support_routed", "snapkv_mla_adapted")
RETENTION_PERCENTS = (40, 50, 60, 70, 80)


@dataclass(frozen=True)
class CurveProtocol:
    tasks: tuple[str, ...] = TASKS
    samples_per_task: int = 10
    retention_percents: tuple[int, ...] = RETENTION_PERCENTS
    methods: tuple[str, ...] = COMPRESSED_METHODS
    max_context_tokens: int = 8192
    score_queries: int = 512

    @property
    def expected_records(self) -> int:
        conditions = 1 + len(self.retention_percents) * len(self.methods)
        return len(self.tasks) * self.samples_per_task * conditions


def build_expected_keys(selected, protocol: CurveProtocol):
    keys = []
    for task in protocol.tasks:
        for index, row in enumerate(selected[task]):
            sample_id = str(row.get("_id", index))
            keys.append((task, sample_id, "full_cache", 100))
            for retention in protocol.retention_percents:
                for method in protocol.methods:
                    keys.append((task, sample_id, method, int(retention)))
    return keys


def _record_key(row):
    return (
        row["task"],
        str(row["sample_id"]),
        row["method"],
        int(row["retention_percent"]),
    )


def validate_curve_grid(records, selected, protocol: CurveProtocol) -> int:
    expected = set(build_expected_keys(selected, protocol))
    observed = [_record_key(row) for row in records]
    if len(observed) != len(set(observed)):
        raise RuntimeError("duplicate LongBench compression-curve keys")
    missing = expected - set(observed)
    extra = set(observed) - expected
    if missing or extra:
        raise RuntimeError(
            f"incomplete LongBench compression curve: "
            f"missing={len(missing)}, extra={len(extra)}"
        )
    return len(expected)


def validate_matched_physical_budgets(records, protocol: CurveProtocol) -> None:
    groups = {}
    for row in records:
        if row["method"] == "full_cache":
            continue
        key = row["task"], str(row["sample_id"]), int(row["retention_percent"])
        groups.setdefault(key, {})[row["method"]] = row

    for key, by_method in groups.items():
        if not all(method in by_method for method in protocol.methods):
            continue
        matched = [by_method[method] for method in protocol.methods]
        if len({int(row["target_cache_entries"]) for row in matched}) != 1:
            raise RuntimeError(f"target cache entries differ for {key}")
        if len({int(row["final_cache_entries"]) for row in matched}) != 1:
            raise RuntimeError(f"final cache entries differ for {key}")
        if len({int(row["physical_cache_bytes"]) for row in matched}) != 1:
            raise RuntimeError(f"physical cache bytes differ for {key}")


def physical_cache_bytes_from_lengths(
    lengths, *, latent_width: int, rope_width: int, element_size: int
) -> int:
    return int(sum(int(length) for length in lengths)) * (
        int(latent_width) + int(rope_width)
    ) * int(element_size)


def _scope_name(task_count: int) -> str:
    return "eight_task_macro" if task_count == 8 else f"{task_count}_task_macro"


def _condition_order(protocol: CurveProtocol):
    yield "full_cache", 100
    for retention in protocol.retention_percents:
        for method in protocol.methods:
            yield method, int(retention)


def _is_pareto(point, rows) -> bool:
    for other in rows:
        no_more_memory = other["mean_physical_cache_bytes"] <= point["mean_physical_cache_bytes"]
        no_less_quality = other["score"] >= point["score"]
        strictly_better = (
            other["mean_physical_cache_bytes"] < point["mean_physical_cache_bytes"]
            or other["score"] > point["score"]
        )
        if no_more_memory and no_less_quality and strictly_better:
            return False
    return True


def _mean(values):
    return sum(values) / len(values)


def _write_csv(path: Path, rows) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def _plot_curve(path: Path, task_rows, macro_rows, protocol: CurveProtocol) -> None:
    panels = [*protocol.tasks, _scope_name(len(protocol.tasks))]
    columns = 3
    rows = (len(panels) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(10.0, 2.45 * rows), squeeze=False)
    colors = {
        "effective_support_routed": "#D94B4B",
        "snapkv_mla_adapted": "#4C86C6",
    }
    labels = {
        "effective_support_routed": "CarveKV",
        "snapkv_mla_adapted": "SnapKV-style MLA",
    }
    all_rows = [*task_rows, *macro_rows]
    for axis, scope in zip(axes.flat, panels):
        scoped = [row for row in all_rows if row["scope"] == scope]
        full = [row for row in scoped if row["method"] == "full_cache"]
        for method in protocol.methods:
            points = sorted(
                (row for row in scoped if row["method"] == method),
                key=lambda row: row["mean_physical_cache_bytes"],
            )
            axis.plot(
                [row["mean_physical_cache_bytes"] / 2**20 for row in points],
                [row["score"] for row in points],
                marker="o",
                linewidth=1.4,
                markersize=3.8,
                color=colors[method],
                label=labels[method],
            )
        if full:
            axis.scatter(
                full[0]["mean_physical_cache_bytes"] / 2**20,
                full[0]["score"],
                marker="*", s=55, color="#444444", label="Full cache", zorder=3,
            )
        axis.set_title(scope.replace("_", " "))
        axis.grid(axis="both", color="#DDDDDD", linewidth=0.5)
        axis.set_axisbelow(True)
        axis.set_xlabel("Mean physical cache (MiB)")
        axis.set_ylabel("LongBench score")
        axis.spines[["top", "right"]].set_visible(False)
    for axis in axes.flat[len(panels):]:
        axis.set_visible(False)
    handles, legend_labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, format="pdf", bbox_inches="tight")
    plt.close(fig)


def summarize_curve(output_dir, records, protocol: CurveProtocol) -> None:
    output_dir = Path(output_dir)
    task_rows = []
    for task in protocol.tasks:
        for method, retention in _condition_order(protocol):
            group = [
                row for row in records
                if row["task"] == task
                and row["method"] == method
                and int(row["retention_percent"]) == retention
            ]
            if not group:
                continue
            task_rows.append({
                "scope": task,
                "method": method,
                "retention_percent": retention,
                "score": _mean([float(row["score"]) for row in group]),
                "samples": len(group),
                "mean_effective_context_tokens": _mean([
                    int(row["effective_context_tokens"]) for row in group
                ]),
                "mean_target_cache_entries": _mean([
                    int(row["target_cache_entries"]) for row in group
                ]),
                "mean_final_cache_entries": _mean([
                    int(row["final_cache_entries"]) for row in group
                ]),
                "mean_physical_cache_bytes": _mean([
                    int(row["physical_cache_bytes"]) for row in group
                ]),
                "mean_runtime_seconds": _mean([
                    float(row["runtime_seconds"]) for row in group
                ]),
            })

    macro_rows = []
    macro_scope = _scope_name(len(protocol.tasks))
    for method, retention in _condition_order(protocol):
        groups = [
            row for row in task_rows
            if row["method"] == method and row["retention_percent"] == retention
        ]
        if len(groups) != len(protocol.tasks):
            continue
        raw = [
            row for row in records
            if row["method"] == method
            and int(row["retention_percent"]) == retention
        ]
        macro_rows.append({
            "scope": macro_scope,
            "method": method,
            "retention_percent": retention,
            "score": _mean([row["score"] for row in groups]),
            "samples": len(raw),
            "mean_effective_context_tokens": _mean([
                int(row["effective_context_tokens"]) for row in raw
            ]),
            "mean_target_cache_entries": _mean([
                int(row["target_cache_entries"]) for row in raw
            ]),
            "mean_final_cache_entries": _mean([
                int(row["final_cache_entries"]) for row in raw
            ]),
            "mean_physical_cache_bytes": _mean([
                int(row["physical_cache_bytes"]) for row in raw
            ]),
            "mean_runtime_seconds": _mean([
                float(row["runtime_seconds"]) for row in raw
            ]),
        })
    for row in macro_rows:
        row["is_pareto"] = _is_pareto(row, macro_rows)

    _write_csv(output_dir / "table_compression_curve.csv", task_rows)
    _write_csv(output_dir / "macro_compression_curve.csv", macro_rows)
    atomic_write_json(output_dir / "summary.json", {
        "protocol": asdict(protocol),
        "observed_records": len(records),
        "expected_records": protocol.expected_records,
        "complete": len(records) == protocol.expected_records,
        "task_rows": task_rows,
        "macro_rows": macro_rows,
    })
    if macro_rows:
        _plot_curve(
            output_dir / "compression_curve.pdf", task_rows, macro_rows, protocol
        )


def _session_limit_reached(started: float, limit_minutes: float | None) -> bool:
    return (
        limit_minutes is not None
        and limit_minutes > 0
        and time.perf_counter() - started >= limit_minutes * 60.0
    )


def run(args) -> int:
    session_started = time.perf_counter()
    started_at = datetime.now(timezone.utc).isoformat()
    protocol = CurveProtocol()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    config = json.loads(CONFIG.read_text(encoding="utf-8"))

    set_hf_endpoint(args.hf_endpoint)
    seed_everything(args.seed)
    records_by_task = {
        task: load_longbench_records(task) for task in protocol.tasks
    }
    selected, sample_manifest = resolve_longbench_manifest(
        records_by_task,
        output_dir / "samples.json",
        count=protocol.samples_per_task,
        seed=args.seed,
        resume=args.resume,
    )
    expected = set(build_expected_keys(selected, protocol))
    run_parameters = {
        "model_path": str(args.model_path),
        "seed": int(args.seed),
        "dtype": args.dtype,
        "device": args.device,
        "max_context_tokens": protocol.max_context_tokens,
        "score_queries": protocol.score_queries,
    }
    write_or_validate_manifest(
        output_dir / "manifest.json",
        {
            **collect_environment(args.model_path),
            "parameters": run_parameters,
            "protocol": {
                **asdict(protocol),
                "expected_records": protocol.expected_records,
                "sample_selection": sample_manifest["selection"],
            },
        },
        resume=args.resume,
    )
    store = JsonlStore(
        output_dir / "predictions.jsonl",
        key_fields=("task", "sample_id", "method", "retention_percent"),
        resume=args.resume,
    )
    records = store.records()
    completed_keys = {_record_key(row) for row in records}
    if completed_keys == expected:
        validate_curve_grid(records, selected, protocol)
        validate_matched_physical_budgets(records, protocol)
        summarize_curve(output_dir, records, protocol)
        print(f"Compression curve already complete: {len(records)}/880.", flush=True)
        return 0

    tracker = RuntimeTracker(
        output_dir / "runtime.json",
        preset="longbench_compression_curve_8x10",
        expected=protocol.expected_records,
        initial_completed=len(records),
        session_started_monotonic=session_started,
        run_started_at=started_at,
    )
    model, tokenizer = load_local_model(
        args.model_path, dtype=args.dtype, device=args.device
    )
    strata = {
        (row["task"], str(row["_id"])): row["stratum"]
        for row in sample_manifest["samples"]
    }
    latent_width = int(model.config.kv_lora_rank)
    rope_width = int(model.config.qk_rope_head_dim)
    layers = int(model.config.num_hidden_layers)
    element_size = next(model.parameters()).element_size()
    timed_out = False

    for task in protocol.tasks:
        for index, row in enumerate(selected[task]):
            sample_id = str(row.get("_id", index))
            prompt = config[task]["prompt"].format(
                context=row["context"], input=row["input"]
            )
            token_ids = middle_truncate(
                tokenizer.encode(prompt, add_special_tokens=True),
                protocol.max_context_tokens,
            )
            input_ids = torch.tensor([token_ids], device=args.device)
            for method, retention in _condition_order(protocol):
                key = task, sample_id, method, retention
                if key in completed_keys:
                    continue
                if _session_limit_reached(session_started, args.max_runtime_minutes):
                    timed_out = True
                    break

                target = (
                    len(token_ids)
                    if method == "full_cache"
                    else target_cache_entries(
                        len(token_ids), retention / 100.0, protected=20
                    )
                )
                metadata = configure_method(
                    model,
                    method,
                    None if method == "full_cache" else target,
                    score_queries=protocol.score_queries,
                )
                started = time.perf_counter()
                try:
                    with torch.inference_mode():
                        generated = model.generate(
                            input_ids,
                            **deterministic_generation_kwargs(
                                input_ids,
                                eos_token_id=tokenizer.eos_token_id,
                                max_new_tokens=int(config[task]["max_gen"]),
                            ),
                        )
                    stats = model.get_last_eviction_stats()
                    if method == "full_cache":
                        final_lengths = [len(token_ids)] * layers
                    else:
                        assert_matched_budget(stats, target)
                        final_lengths = [int(value) for value in stats["final_cache_lengths"]]
                    if len(set(final_lengths)) != 1:
                        raise RuntimeError(
                            f"nonuniform physical cache lengths for {key}: {final_lengths}"
                        )
                    prediction = tokenizer.decode(
                        generated[0, len(token_ids):], skip_special_tokens=True
                    )
                    physical_bytes = physical_cache_bytes_from_lengths(
                        final_lengths,
                        latent_width=latent_width,
                        rope_width=rope_width,
                        element_size=element_size,
                    )
                    appended = store.append({
                        "task": task,
                        "sample_id": sample_id,
                        "category": config[task]["category"],
                        "stratum": strata[(task, sample_id)],
                        "method": method,
                        "retention_percent": retention,
                        "prediction": prediction,
                        "answers": list(row["answers"]),
                        "score": score_example(task, prediction, row["answers"]),
                        "original_length": int(row.get("length", len(token_ids))),
                        "effective_context_tokens": len(token_ids),
                        "target_cache_entries": target,
                        "final_cache_entries": final_lengths[0],
                        "final_cache_lengths": final_lengths,
                        "physical_cache_bytes": physical_bytes,
                        "runtime_seconds": time.perf_counter() - started,
                        "router_stats": stats.get("router"),
                        "method_metadata": metadata,
                    })
                except Exception as exc:
                    record_failure(
                        output_dir / "failures.jsonl",
                        key={
                            "task": task,
                            "sample_id": sample_id,
                            "method": method,
                            "retention_percent": retention,
                        },
                        exc=exc,
                    )
                    raise
                finally:
                    model.clear_eviction_experiment_state()
                if appended:
                    completed_keys.add(key)
                    records = store.records()
                    validate_matched_physical_budgets(records, protocol)
                    runtime = tracker.update(len(records))
                    remaining = runtime["projected_remaining_seconds"]
                    remaining_text = (
                        "unknown" if remaining is None else f"{remaining / 3600:.2f}h"
                    )
                    print(
                        f"Compression curve {len(records)}/{protocol.expected_records}; "
                        f"task={task}; method={method}; retention={retention}; "
                        f"remaining={remaining_text}",
                        flush=True,
                    )
            del input_ids
            if timed_out:
                break
        if timed_out:
            break

    records = store.records()
    complete = {_record_key(row) for row in records} == expected
    if complete:
        validate_curve_grid(records, selected, protocol)
    validate_matched_physical_budgets(records, protocol)
    summarize_curve(output_dir, records, protocol)
    tracker.update(len(records), finished=complete)
    failures = failure_counts(
        output_dir / "failures.jsonl",
        key_fields=("task", "sample_id", "method", "retention_percent"),
        successful_keys={_record_key(row) for row in records},
    )
    atomic_write_json(output_dir / "status.json", {
        "status": "complete" if complete else "time_limit" if timed_out else "incomplete",
        "complete": complete,
        "expected_records": protocol.expected_records,
        "observed_records": len(records),
        "missing_records": len(expected - {_record_key(row) for row in records}),
        **failures,
    })
    return 0


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default=".")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-runtime-minutes", type=float, default=None)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--hf-endpoint", default=None)
    return parser


if __name__ == "__main__":
    raise SystemExit(run(build_parser().parse_args()))
