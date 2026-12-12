"""Adaptive versus equal-average fixed physical-budget validation."""

from __future__ import annotations

import argparse
import bisect
import csv
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from transformers.cache_utils import DynamicCache

from .common import (
    JsonlStore,
    RuntimeTracker,
    add_common_arguments,
    atomic_write_json,
    collect_environment,
    load_local_model,
    seed_everything,
    set_hf_endpoint,
    write_or_validate_manifest,
)
from .model_adapter import assert_matched_budget, cache_lengths, configure_method
from .protocols import protocol_metadata, resolve_protocol
from .suffix_ppl_matched_budget import (
    _load_codesearchnet_test,
    _resolve_window_manifest,
    build_suffix_forward_inputs,
    corpus_perplexity,
    suffix_nll,
)


CONDITIONS = ("full_cache", "adaptive", "fixed_equal_average")


def _realisable_targets(seq_len: int, protected: int, pool_ratio: int) -> list[int]:
    protected = min(int(seq_len), max(0, int(protected)))
    if pool_ratio <= 0:
        return list(range(protected, int(seq_len) + 1))
    return sorted({
        original + (int(seq_len) - original) // int(pool_ratio)
        for original in range(protected, int(seq_len) + 1)
    })


def _nearest(values: list[int], target: int) -> int:
    offset = bisect.bisect_left(values, int(target))
    candidates = values[max(0, offset - 1): min(len(values), offset + 1)]
    return min(candidates, key=lambda value: (abs(value - target), value))


def match_equal_average_physical_budget(
    *,
    sequence_lengths: Iterable[int],
    adaptive_physical_entries: Iterable[int],
    protected_tokens: int,
    pool_ratio: int,
    tolerance: float = 0.005,
) -> dict:
    """Find one retention ratio matching adaptive mean physical retention."""
    lengths = [int(value) for value in sequence_lengths]
    adaptive = [int(value) for value in adaptive_physical_entries]
    if not lengths or len(lengths) != len(adaptive):
        raise ValueError("sequence lengths and adaptive entries must be paired")
    if any(length < 1 for length in lengths):
        raise ValueError("sequence lengths must be positive")
    if any(not 0 < entry <= length for entry, length in zip(adaptive, lengths)):
        raise ValueError("adaptive physical entries must lie within each sequence")

    targets_by_length = {
        length: _realisable_targets(length, protected_tokens, pool_ratio)
        for length in set(lengths)
    }
    adaptive_mean = float(np.mean([
        entry / length for entry, length in zip(adaptive, lengths)
    ]))
    best = None
    for ratio in np.linspace(0.0, 1.0, 10_001):
        targets = [
            _nearest(
                targets_by_length[length],
                int(np.floor(length * float(ratio) + 0.5)),
            )
            for length in lengths
        ]
        fixed_mean = float(np.mean([
            target / length for target, length in zip(targets, lengths)
        ]))
        candidate = (
            abs(fixed_mean - adaptive_mean),
            abs(float(ratio) - adaptive_mean),
            float(ratio),
            targets,
            fixed_mean,
        )
        if best is None or candidate[:2] < best[:2]:
            best = candidate
    error, _, ratio, targets, fixed_mean = best
    if error > tolerance:
        raise RuntimeError(
            f"fixed physical budget misses adaptive mean by {error:.6f}; "
            f"tolerance is {tolerance:.6f}"
        )
    return {
        "fixed_retention_ratio": ratio,
        "adaptive_mean_retention": adaptive_mean,
        "fixed_mean_retention": fixed_mean,
        "absolute_mean_retention_error": float(error),
        "target_entries": targets,
        "protected_tokens": int(protected_tokens),
        "pool_ratio": int(pool_ratio),
    }


def summarize_validation_rows(rows: list[dict]) -> list[dict]:
    """Summarize paired quality and realized physical retention."""
    window_ids = sorted({str(row["window_id"]) for row in rows})
    observed = [(str(row["window_id"]), row["condition"]) for row in rows]
    expected = {(window_id, condition) for window_id in window_ids for condition in CONDITIONS}
    if len(observed) != len(set(observed)) or set(observed) != expected:
        raise RuntimeError("adaptive validation rows are not a complete paired grid")
    adaptive = {
        str(row["window_id"]): float(row["nll_sum"]) / int(row["scored_tokens"])
        for row in rows if row["condition"] == "adaptive"
    }
    summary = []
    for condition in CONDITIONS:
        selected = sorted(
            (row for row in rows if row["condition"] == condition),
            key=lambda row: str(row["window_id"]),
        )
        mean_nll = [float(row["nll_sum"]) / int(row["scored_tokens"]) for row in selected]
        retentions = [
            int(row["physical_cache_tokens"]) / int(row["logical_prefix_tokens"])
            for row in selected
        ]
        deltas = [
            value - adaptive[str(row["window_id"])]
            for value, row in zip(mean_nll, selected)
        ]
        summary.append({
            "condition": condition,
            "suffix_ppl": corpus_perplexity(selected),
            "paired_mean_nll_delta_vs_adaptive": float(np.mean(deltas)),
            "mean_physical_retention": float(np.mean(retentions)),
            "std_physical_retention": float(np.std(retentions, ddof=1)) if len(retentions) > 1 else 0.0,
            "min_physical_retention": float(np.min(retentions)),
            "max_physical_retention": float(np.max(retentions)),
            "windows": len(selected),
            "scored_tokens": sum(int(row["scored_tokens"]) for row in selected),
        })
    return summary


def _evaluate_window(
    *, model, window: dict, condition: str, target_entries: int | None,
    score_queries: int, device: str,
) -> dict:
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition {condition!r}")
    method = "full_cache" if condition == "full_cache" else "effective_support_routed"
    configured_target = None if condition != "fixed_equal_average" else int(target_entries)
    metadata = configure_method(
        model, method, configured_target, score_queries,
        collect_budget_diagnostics=(condition == "adaptive"),
    )
    prefix_ids = list(window["prefix_ids"])
    suffix_ids = list(window["suffix_ids"])
    cache = DynamicCache()
    prefix = torch.tensor([prefix_ids], dtype=torch.long, device=device)
    suffix = torch.tensor([suffix_ids], dtype=torch.long, device=device)
    started = time.perf_counter()
    with torch.inference_mode():
        prefix_output = model.model(
            input_ids=prefix, past_key_values=cache, use_cache=True, return_dict=True,
        )
        cache = prefix_output.past_key_values
        prefix_last_logits = model.lm_head(prefix_output.last_hidden_state[:, -1, :])
        stats = model.get_last_eviction_stats()
        if configured_target is not None:
            assert_matched_budget(stats, configured_target)
        lengths = cache_lengths(cache)
        if not lengths or len(set(lengths)) != 1:
            raise AssertionError(f"inconsistent physical cache lengths: {lengths}")
        physical_past = lengths[0]
        expected = len(prefix_ids) if condition == "full_cache" else (
            configured_target if configured_target is not None else physical_past
        )
        if physical_past != expected:
            raise AssertionError(
                f"physical cache has {physical_past} entries; expected {expected}"
            )
        position_ids, attention_mask = build_suffix_forward_inputs(
            physical_past_length=physical_past,
            logical_prefix_length=len(prefix_ids),
            suffix_length=len(suffix_ids),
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
        nll_sum, scored_tokens = suffix_nll(prefix_last_logits, suffix_logits, suffix)
    return {
        "window_id": str(window["window_id"]),
        "condition": condition,
        "model_method": method,
        "nll_sum": nll_sum,
        "scored_tokens": scored_tokens,
        "mean_nll": nll_sum / scored_tokens,
        "logical_prefix_tokens": len(prefix_ids),
        "logical_suffix_tokens": len(suffix_ids),
        "physical_cache_tokens": int(physical_past),
        "physical_retention": physical_past / len(prefix_ids),
        "target_cache_entries": configured_target,
        "runtime_seconds": time.perf_counter() - started,
        "method_metadata": metadata,
        "adaptive_budget": stats.get("adaptive_budget"),
        "router": stats.get("router"),
        "eviction_stats": stats.get("per_layer"),
    }


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def _write_plots(out: Path, rows: list[dict], match: dict) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    adaptive = [row for row in rows if row["condition"] == "adaptive"]
    retentions = [float(row["physical_retention"]) for row in adaptive]
    fig, axis = plt.subplots(figsize=(5.5, 3.5))
    axis.hist(retentions, bins=min(20, max(5, len(retentions))), color="#2A9D8F", alpha=0.85)
    axis.axvline(match["fixed_mean_retention"], color="#E76F51", linestyle="--", label="equal-average fixed")
    axis.set_xlabel("Realized physical retention")
    axis.set_ylabel("Samples")
    axis.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "fig_adaptive_retention_hist.pdf", bbox_inches="tight")
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(5.5, 3.5))
    knee_fractions = []
    coverage_fractions = []
    for row in adaptive:
        details = row.get("adaptive_budget") or {}
        curve = details.get("cumulative_score_mass")
        n = int(details.get("eligible_mid_tokens", 0))
        if not curve or n < 1:
            continue
        x = np.arange(1, len(curve) + 1) / len(curve)
        axis.plot(x, curve, color="#457B9D", alpha=0.08, linewidth=0.7)
        knee_fractions.append(int(details["knee_k"]) / n)
        coverage_fractions.append(int(details["coverage_k"]) / n)
    if knee_fractions:
        axis.axvline(float(np.mean(knee_fractions)), color="#F4A261", linestyle=":", label="mean knee")
        axis.axvline(float(np.mean(coverage_fractions)), color="#E76F51", linestyle="--", label="mean coverage crossing")
    axis.set_xlabel("Fraction of ranked middle tokens")
    axis.set_ylabel("Cumulative normalized score mass")
    axis.set_xlim(0.0, 1.0)
    axis.set_ylim(0.0, 1.02)
    axis.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "fig_adaptive_curves.pdf", bbox_inches="tight")
    plt.close(fig)


def run(args: argparse.Namespace) -> int:
    session_started = time.perf_counter()
    run_started_at = datetime.now(timezone.utc).isoformat()
    set_hf_endpoint(args.hf_endpoint)
    seed_everything(args.seed)
    protocol = resolve_protocol(
        "suffix_ppl", smoke=args.smoke_test, calibration=args.calibration,
        full_scale=args.full_scale, review_scale=args.review_scale,
    )
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    model, tokenizer = load_local_model(args.model_path, dtype=args.dtype, device=args.device)
    dataset, dataset_metadata = _load_codesearchnet_test()
    windows, window_manifest = _resolve_window_manifest(
        out / "suffix_windows.json", dataset=dataset,
        dataset_metadata=dataset_metadata, tokenizer=tokenizer,
        protocol=protocol, resume=args.resume,
    )
    resolved = protocol_metadata(
        protocol, seed=args.seed,
        sample_selection="deterministic_contiguous_token_windows",
    )
    resolved.update({
        "conditions": list(CONDITIONS),
        "adaptive_method": "effective_support_routed",
        "fixed_match": "equal_mean_physical_retention",
        "match_tolerance": float(args.match_tolerance),
        "score_queries": int(args.score_queries),
    })
    write_or_validate_manifest(
        out / "manifest.json",
        {**collect_environment(args.model_path), "parameters": vars(args),
         "protocol": resolved, "dataset": window_manifest["dataset"],
         "tokenizer": window_manifest["tokenizer"]},
        resume=args.resume,
    )
    store = JsonlStore(
        out / "adaptive_budget_raw.jsonl",
        key_fields=("window_id", "condition"), resume=args.resume,
    )
    expected = len(windows) * len(CONDITIONS)
    tracker = RuntimeTracker(
        out / "runtime.json", preset=f"adaptive_{protocol.preset}",
        expected=expected, initial_completed=len(store.records()),
        session_started_monotonic=session_started, run_started_at=run_started_at,
    )

    completed = len(store.records())
    for window in windows:
        for condition in ("full_cache", "adaptive"):
            key = {"window_id": str(window["window_id"]), "condition": condition}
            if store.contains(key):
                continue
            try:
                store.append(_evaluate_window(
                    model=model, window=window, condition=condition,
                    target_entries=None, score_queries=args.score_queries,
                    device=args.device,
                ))
            finally:
                model.clear_eviction_experiment_state()
            completed += 1
            tracker.update(completed)

    adaptive_rows = sorted(
        (row for row in store.records() if row["condition"] == "adaptive"),
        key=lambda row: row["window_id"],
    )
    if len(adaptive_rows) != len(windows):
        raise RuntimeError("adaptive stage is incomplete; fixed matching is not valid")
    match = match_equal_average_physical_budget(
        sequence_lengths=[int(row["logical_prefix_tokens"]) for row in adaptive_rows],
        adaptive_physical_entries=[int(row["physical_cache_tokens"]) for row in adaptive_rows],
        protected_tokens=args.protected_tokens,
        pool_ratio=args.pool_ratio,
        tolerance=args.match_tolerance,
    )
    match["window_ids"] = [row["window_id"] for row in adaptive_rows]
    match_path = out / "equal_average_fixed_budget.json"
    if match_path.exists():
        existing = json.loads(match_path.read_text(encoding="utf-8"))
        if existing != match:
            raise ValueError("existing fixed-budget match differs from adaptive results")
    else:
        atomic_write_json(match_path, match)
    fixed_by_id = dict(zip(match["window_ids"], match["target_entries"]))
    windows_by_id = {str(window["window_id"]): window for window in windows}
    for window_id in match["window_ids"]:
        key = {"window_id": window_id, "condition": "fixed_equal_average"}
        if store.contains(key):
            continue
        try:
            store.append(_evaluate_window(
                model=model, window=windows_by_id[window_id],
                condition="fixed_equal_average",
                target_entries=fixed_by_id[window_id],
                score_queries=args.score_queries, device=args.device,
            ))
        finally:
            model.clear_eviction_experiment_state()
        completed += 1
        tracker.update(completed)

    rows = store.records()
    summary = summarize_validation_rows(rows)
    _write_csv(out / "table_adaptive_vs_fixed.csv", summary)
    atomic_write_json(out / "summary.json", {"protocol": resolved, "match": match, "rows": summary})
    atomic_write_json(out / "paper_numbers.json", {
        "adaptive_budget_validation": {
            row["condition"]: row for row in summary
        },
        "fixed_match": match,
    })
    _write_plots(out, rows, match)
    tracker.update(len(rows), finished=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser, include_review_scale=True)
    parser.add_argument("--score-queries", type=int, default=512)
    parser.add_argument("--protected-tokens", type=int, default=20)
    parser.add_argument("--pool-ratio", type=int, default=4)
    parser.add_argument("--match-tolerance", type=float, default=0.005)
    return parser


if __name__ == "__main__":
    raise SystemExit(run(build_parser().parse_args()))
