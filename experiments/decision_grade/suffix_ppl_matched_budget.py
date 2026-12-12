"""Canonical matched-physical-budget suffix-perplexity evaluation."""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache

from .common import (
    JsonlStore,
    RuntimeTracker,
    add_common_arguments,
    atomic_write_json,
    collect_environment,
    failure_counts,
    load_local_model,
    record_failure,
    seed_everything,
    set_hf_endpoint,
    write_or_validate_manifest,
)
from .datasets import deterministic_suffix_windows
from .model_adapter import (
    assert_matched_budget,
    cache_lengths,
    configure_method,
    target_cache_entries,
)
from .protocols import protocol_metadata, resolve_protocol
from .statistics import paired_bootstrap_mean_ci


DATASET_ID = "code-search-net/code_search_net"
DATASET_CONFIG = "python"
DATASET_SPLIT = "test"


def build_suffix_forward_inputs(
    *, physical_past_length: int, logical_prefix_length: int,
    suffix_length: int, device,
):
    """Create true logical RoPE positions and a physical-cache attention mask."""
    if min(physical_past_length, logical_prefix_length) < 0 or suffix_length < 1:
        raise ValueError("cache/prefix lengths must be non-negative and suffix non-empty")
    position_ids = torch.arange(
        logical_prefix_length,
        logical_prefix_length + suffix_length,
        dtype=torch.long,
        device=device,
    ).unsqueeze(0)
    attention_mask = torch.ones(
        (1, physical_past_length + suffix_length),
        dtype=torch.long,
        device=device,
    )
    return position_ids, attention_mask


def suffix_nll(prefix_last_logits, suffix_logits, suffix_ids):
    """Score every suffix token, including the first token after the prefix."""
    if suffix_ids.ndim != 2 or suffix_ids.shape[0] != 1:
        raise ValueError("suffix_ids must have shape [1, suffix_length]")
    predictors = torch.cat(
        [prefix_last_logits.unsqueeze(1), suffix_logits[:, :-1, :]], dim=1,
    )
    if predictors.shape[:2] != suffix_ids.shape:
        raise ValueError("logits and suffix targets have incompatible lengths")
    nll = F.cross_entropy(
        predictors.float().reshape(-1, predictors.shape[-1]),
        suffix_ids.reshape(-1),
        reduction="sum",
    )
    return float(nll.item()), int(suffix_ids.numel())


def corpus_perplexity(rows):
    total_nll = sum(float(row["nll_sum"]) for row in rows)
    total_tokens = sum(int(row["scored_tokens"]) for row in rows)
    if total_tokens < 1:
        raise ValueError("perplexity requires at least one scored token")
    return math.exp(total_nll / total_tokens)


def validate_complete_grid(rows, window_ids, methods):
    expected = {(str(window_id), method) for window_id in window_ids for method in methods}
    observed = [(str(row["window_id"]), row["method"]) for row in rows]
    counts = Counter(observed)
    duplicates = [key for key, count in counts.items() if count > 1]
    if duplicates:
        raise RuntimeError(f"duplicate suffix-PPL cells: {len(duplicates)}")
    missing, extra = expected - set(observed), set(observed) - expected
    if missing or extra:
        raise RuntimeError(
            f"incomplete suffix-PPL grid: missing={len(missing)}, extra={len(extra)}"
        )
    return len(expected)


def evaluate_window(
    *, model, window, method: str, retained_ratio: float,
    score_queries: int, device, protected_tokens: int = 20,
):
    """Evaluate one method/window cell with a fresh cache."""
    prefix_ids = list(window["prefix_ids"])
    suffix_ids_list = list(window["suffix_ids"])
    target = None
    if method != "full_cache":
        target = target_cache_entries(
            len(prefix_ids), retained_ratio, protected=protected_tokens,
        )
    method_metadata = configure_method(model, method, target, score_queries)
    cache = DynamicCache()
    prefix = torch.tensor([prefix_ids], dtype=torch.long, device=device)
    suffix = torch.tensor([suffix_ids_list], dtype=torch.long, device=device)
    started = time.perf_counter()
    with torch.inference_mode():
        prefix_output = model.model(
            input_ids=prefix,
            past_key_values=cache,
            use_cache=True,
            return_dict=True,
        )
        cache = prefix_output.past_key_values
        prefix_last_logits = model.lm_head(
            prefix_output.last_hidden_state[:, -1, :]
        )
        stats = model.get_last_eviction_stats()
        if target is not None:
            assert_matched_budget(stats, target)
        lengths = cache_lengths(cache)
        if not lengths or len(set(lengths)) != 1:
            raise AssertionError(f"cache layers have inconsistent physical lengths: {lengths}")
        physical_past = lengths[0]
        expected_physical = len(prefix_ids) if target is None else target
        if physical_past != expected_physical:
            raise AssertionError(
                f"physical cache has {physical_past} entries; expected {expected_physical}"
            )
        position_ids, attention_mask = build_suffix_forward_inputs(
            physical_past_length=physical_past,
            logical_prefix_length=len(prefix_ids),
            suffix_length=len(suffix_ids_list),
            device=device,
        )
        suffix_output = model.model(
            input_ids=suffix,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=cache,
            use_cache=True,
            return_dict=True,
        )
        suffix_logits = model.lm_head(suffix_output.last_hidden_state)
        nll_sum, scored_tokens = suffix_nll(
            prefix_last_logits, suffix_logits, suffix,
        )
    return {
        "window_id": str(window["window_id"]),
        "method": method,
        "nll_sum": nll_sum,
        "scored_tokens": scored_tokens,
        "mean_nll": nll_sum / scored_tokens,
        "logical_prefix_tokens": len(prefix_ids),
        "logical_suffix_tokens": len(suffix_ids_list),
        "physical_cache_tokens": physical_past,
        "target_cache_entries": target,
        "runtime_seconds": time.perf_counter() - started,
        "method_metadata": method_metadata,
        "eviction_stats": stats,
    }


def _load_codesearchnet_test():
    from datasets import load_dataset
    dataset = load_dataset(DATASET_ID, DATASET_CONFIG, split=DATASET_SPLIT)
    metadata = {
        "repo_id": DATASET_ID,
        "config": DATASET_CONFIG,
        "split": DATASET_SPLIT,
        "fingerprint": getattr(dataset, "_fingerprint", None),
    }
    return dataset, metadata


def _resolve_window_manifest(path, *, dataset, dataset_metadata, tokenizer,
                             protocol, resume):
    destination = Path(path)
    parameters = {
        "count": protocol.windows,
        "prefix_length": protocol.prefix_length,
        "suffix_length": protocol.suffix_length,
        "stride": protocol.stride,
        "text_field": "whole_func_string",
    }
    if destination.exists():
        if not resume:
            raise FileExistsError(f"window manifest already exists: {destination}")
        manifest = json.loads(destination.read_text(encoding="utf-8"))
        if manifest.get("parameters") != parameters:
            raise ValueError("existing suffix-window manifest has different parameters")
        if manifest.get("dataset") != dataset_metadata:
            raise ValueError("existing suffix-window manifest has different dataset metadata")
        return manifest["windows"], manifest
    windows = deterministic_suffix_windows(
        dataset,
        tokenizer,
        text_field="whole_func_string",
        domain="codesearchnet-python-test",
        count=protocol.windows,
        prefix_length=protocol.prefix_length,
        suffix_length=protocol.suffix_length,
        stride=protocol.stride,
    )
    manifest = {
        "dataset": dataset_metadata,
        "tokenizer": {
            "name_or_path": str(getattr(tokenizer, "name_or_path", "unknown")),
            "class": type(tokenizer).__name__,
        },
        "parameters": parameters,
        "windows": windows,
    }
    atomic_write_json(destination, manifest)
    return windows, manifest


def summarize(out, rows, *, methods, window_ids, seed, bootstrap_resamples,
              protocol):
    validate_complete_grid(rows, window_ids, methods)
    by_method = {method: [row for row in rows if row["method"] == method]
                 for method in methods}
    for method_rows in by_method.values():
        method_rows.sort(key=lambda row: row["window_id"])
    reference = by_method["carvekv"]
    reference_by_id = {row["window_id"]: row for row in reference}
    summary_rows = []
    for method in methods:
        method_rows = by_method[method]
        values = [row["mean_nll"] for row in method_rows]
        references = [reference_by_id[row["window_id"]]["mean_nll"]
                      for row in method_rows]
        delta, low, high = paired_bootstrap_mean_ci(
            values, references, seed=seed, n_resamples=bootstrap_resamples,
        )
        summary_rows.append({
            "method": method,
            "perplexity": corpus_perplexity(method_rows),
            "mean_nll_delta_vs_carvekv": delta,
            "delta_ci95_low": low,
            "delta_ci95_high": high,
            "windows": len(method_rows),
            "scored_tokens": sum(row["scored_tokens"] for row in method_rows),
            "budget_violations": 0,
        })
    atomic_write_json(
        out / "summary.json", {"protocol": protocol, "rows": summary_rows},
    )
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=summary_rows[0].keys())
        writer.writeheader()
        writer.writerows(summary_rows)
    lines = [
        "\\begin{tabular}{lrrr}",
        "Method & Suffix PPL & $\\Delta$NLL vs. CarveKV & 95\\% CI \\\\",
        "\\hline",
    ]
    for row in summary_rows:
        lines.append(
            f"{row['method'].replace('_', '-')} & {row['perplexity']:.3f} & "
            f"{row['mean_nll_delta_vs_carvekv']:+.4f} & "
            f"[{row['delta_ci95_low']:+.4f}, {row['delta_ci95_high']:+.4f}] \\\\"
        )
    lines.append("\\end{tabular}")
    (out / "summary.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(args):
    session_started = time.perf_counter()
    run_started_at = datetime.now(timezone.utc).isoformat()
    set_hf_endpoint(args.hf_endpoint)
    seed_everything(args.seed)
    protocol = resolve_protocol(
        "suffix_ppl",
        smoke=args.smoke_test,
        calibration=args.calibration,
        full_scale=args.full_scale,
        review_scale=args.review_scale,
    )
    if args.retained_ratio is not None and args.retained_ratio != protocol.retained_ratio:
        raise ValueError(
            f"--retained-ratio conflicts with preset {protocol.preset}; "
            f"expected {protocol.retained_ratio}"
        )
    retained_ratio = protocol.retained_ratio
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    model, tokenizer = load_local_model(
        args.model_path, dtype=args.dtype, device=args.device,
    )
    dataset, dataset_metadata = _load_codesearchnet_test()
    windows, window_manifest = _resolve_window_manifest(
        out / "suffix_windows.json",
        dataset=dataset,
        dataset_metadata=dataset_metadata,
        tokenizer=tokenizer,
        protocol=protocol,
        resume=args.resume,
    )
    resolved = protocol_metadata(
        protocol, seed=args.seed, retained_ratio=retained_ratio,
        sample_selection="deterministic_contiguous_token_windows",
    )
    write_or_validate_manifest(
        out / "manifest.json",
        {
            **collect_environment(args.model_path),
            "parameters": vars(args),
            "protocol": resolved,
            "dataset": window_manifest["dataset"],
            "tokenizer": window_manifest["tokenizer"],
        },
        resume=args.resume,
    )
    store = JsonlStore(
        out / "raw.jsonl", key_fields=("window_id", "method"), resume=args.resume,
    )
    existing = len(store.records())
    tracker = RuntimeTracker(
        out / "runtime.json", preset=protocol.preset,
        expected=protocol.expected_records, initial_completed=existing,
        session_started_monotonic=session_started, run_started_at=run_started_at,
    )
    completed = existing
    for window in windows:
        for method in protocol.methods:
            key = {"window_id": window["window_id"], "method": method}
            if store.contains(key):
                continue
            try:
                row = evaluate_window(
                    model=model,
                    window=window,
                    method=method,
                    retained_ratio=retained_ratio,
                    score_queries=args.score_queries,
                    device=args.device,
                )
                store.append(row)
            except Exception as exc:
                record_failure(out / "failures.jsonl", key=key, exc=exc)
                model.clear_eviction_experiment_state()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                raise
            model.clear_eviction_experiment_state()
            completed += 1
            runtime = tracker.update(completed)
            if completed == protocol.expected_records or completed % max(
                1, protocol.expected_records // 100
            ) == 0:
                remaining = runtime["projected_remaining_seconds"]
                remaining_text = "unknown" if remaining is None else f"{remaining / 3600:.2f}h"
                print(
                    f"Suffix PPL {completed}/{protocol.expected_records}; "
                    f"elapsed={runtime['elapsed_wall_seconds']/3600:.2f}h; "
                    f"remaining={remaining_text}",
                    flush=True,
                )
    rows = store.records()
    tracker.update(len(rows), finished=True)
    failures = failure_counts(
        out / "failures.jsonl",
        key_fields=("window_id", "method"),
        successful_keys={(row["window_id"], row["method"]) for row in rows},
    )
    summarize(
        out,
        rows,
        methods=protocol.methods,
        window_ids=[window["window_id"] for window in windows],
        seed=args.seed,
        bootstrap_resamples=args.bootstrap_resamples,
        protocol={**resolved, **failures, "observed_valid_records": len(rows)},
    )


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser, include_review_scale=True)
    parser.add_argument("--retained-ratio", type=float, default=None)
    parser.add_argument("--score-queries", type=int, default=512)
    parser.add_argument("--bootstrap-resamples", type=int, default=10_000)
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
