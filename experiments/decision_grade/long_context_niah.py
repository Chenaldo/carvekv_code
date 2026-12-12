"""Resumable 4K--64K calibrated retrieval-quality evaluation."""

from __future__ import annotations

import argparse
import csv
import inspect
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np
import torch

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
from .model_adapter import assert_matched_budget, configure_method, target_cache_entries
from .multigpu import (add_model_parallel_arguments, placement_kwargs, input_device,
                       reset_cuda_peaks, synchronize_devices, memory_snapshot)
from .rebuttal_longbench import generation_memory


PROTOCOL_VERSION = "long_context_v1"
CONTEXTS = (4096, 8192, 16384, 32768, 65536)
DEPTHS = (0.10, 0.30, 0.50, 0.70, 0.90)
NEEDLES = (
    73847, 51293, 88421, 62017, 39584,
    14729, 96351, 42683, 57109, 80933,
    25461, 69713, 34187, 77539, 91847,
    48329, 15673, 86741, 23059, 64927,
)
CONDITIONS = (
    "full_cache",
    "carvekv_fixed_60",
    "carvekv_adaptive",
    "tail_only_fixed_60",
    "snapkv_mla_adapted_fixed_60",
)


def expected_keys(
    contexts: Iterable[int],
    depths: Iterable[float],
    needles: Iterable[int],
    conditions: Iterable[str],
) -> set[tuple[int, float, int, str, str]]:
    return {
        (int(context), float(depth), int(needle), condition, PROTOCOL_VERSION)
        for context in contexts
        for depth in depths
        for needle in needles
        for condition in conditions
    }


def condition_configuration(
    condition: str,
    context: int,
    *,
    fixed_retention: float = 0.60,
    protected_tokens: int = 20,
) -> tuple[str, int | None]:
    if condition == "full_cache":
        return "full_cache", None
    if condition == "carvekv_adaptive":
        return "effective_support_routed", None
    methods = {
        "carvekv_fixed_60": "effective_support_routed",
        "tail_only_fixed_60": "tail_hybrid_100",
        "snapkv_mla_adapted_fixed_60": "snapkv_mla_adapted",
    }
    if condition not in methods:
        raise ValueError(f"unknown NIAH condition {condition!r}")
    return methods[condition], target_cache_entries(
        int(context), float(fixed_retention), protected=int(protected_tokens)
    )


def summarize_niah_rows(rows: list[dict]) -> list[dict]:
    groups: dict[tuple[int, str], list[dict]] = {}
    for row in rows:
        groups.setdefault((int(row["context"]), row["condition"]), []).append(row)
    baseline = {(int(row["context"]), float(row["depth"]), int(row["needle"])): bool(row["hit"])
                for row in rows if row["condition"] == "full_cache"}
    summary = []
    for (context, condition), selected in sorted(groups.items()):
        retentions = [
            int(row["physical_cache_tokens"]) / context for row in selected
        ]
        hits = sum(bool(row["hit"]) for row in selected)
        conditioned = [row for row in selected if baseline.get(
            (context, float(row["depth"]), int(row["needle"])), False)]
        depths = sorted({float(row["depth"]) for row in selected})
        summary.append({
            "context": context,
            "condition": condition,
            "recall": hits / len(selected),
            "hits": hits,
            "trials": len(selected),
            "baseline_conditioned_total": len(conditioned),
            "baseline_conditioned_recall": (sum(bool(r["hit"]) for r in conditioned) / len(conditioned)
                                            if conditioned else None),
            "recall_by_depth": {str(d): float(np.mean([bool(r["hit"]) for r in selected
                                                       if float(r["depth"]) == d])) for d in depths},
            "mean_physical_retention": float(np.mean(retentions)),
            "min_physical_retention": float(np.min(retentions)),
            "max_physical_retention": float(np.max(retentions)),
        })
    return summary


def validate_grid(rows: list[dict], expected: set[tuple]) -> None:
    observed = [
        (int(row["context"]), float(row["depth"]), int(row["needle"]),
         row["condition"], row["protocol_version"])
        for row in rows
    ]
    if len(observed) != len(set(observed)):
        raise RuntimeError("duplicate long-context NIAH result keys")
    missing, extra = expected - set(observed), set(observed) - expected
    if missing or extra:
        raise RuntimeError(
            f"incomplete long-context NIAH grid: missing={len(missing)}, extra={len(extra)}"
        )


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def _write_plot(path: Path, rows: list[dict], conditions: tuple[str, ...]) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, axis = plt.subplots(figsize=(6.4, 4.0))
    markers = ("o", "s", "^", "D", "v", "P")
    for index, condition in enumerate(conditions):
        selected = sorted(
            (row for row in rows if row["condition"] == condition),
            key=lambda row: row["context"],
        )
        if selected:
            axis.plot(
                [row["context"] for row in selected],
                [row["recall"] for row in selected],
                marker=markers[index % len(markers)],
                linewidth=1.8,
                label=condition.replace("_", " "),
            )
    axis.set_xscale("log", base=2)
    axis.set_xticks(CONTEXTS, labels=[f"{value // 1024}K" for value in CONTEXTS])
    axis.set_ylim(0.0, 1.02)
    axis.set_xlabel("Context length")
    axis.set_ylabel("Exact-match recall")
    axis.grid(True, linestyle="--", alpha=0.3)
    axis.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def run(args: argparse.Namespace) -> int:
    from comprehensive_evaluation import _build_niah_prompt, _niah_generate_details

    required = {"n_decoys", "hard_filler", "confusable_decoys"}
    missing = required.difference(inspect.signature(_build_niah_prompt).parameters)
    if missing:
        raise RuntimeError(
            "NIAH prompt builder is missing required parameters: "
            + ", ".join(sorted(missing))
        )
    contexts = tuple(args.contexts or CONTEXTS)
    depths = tuple(DEPTHS)
    needles = tuple(NEEDLES[: args.trials_per_depth])
    conditions = tuple(args.conditions or CONDITIONS)
    if args.smoke_test:
        contexts, depths, needles = (2048,), (0.5,), (NEEDLES[0],)
        conditions = ("full_cache", "carvekv_adaptive")
    expected = expected_keys(contexts, depths, needles, conditions)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    set_hf_endpoint(args.hf_endpoint)
    seed_everything(args.seed)
    manifest = {
        **collect_environment(args.model_path),
        "parameters": vars(args),
        "protocol": {
            "version": PROTOCOL_VERSION,
            "source_sha256": {name: hashlib.sha256((Path(__file__).resolve().parents[2] / name).read_bytes()).hexdigest()
                              for name in ("modeling_deepseek.py", "comprehensive_evaluation.py",
                                           "experiments/decision_grade/long_context_niah.py",
                                           "experiments/decision_grade/common.py",
                                           "experiments/decision_grade/multigpu.py",
                                           "experiments/decision_grade/rebuttal_longbench.py",
                                           "experiments/paper_tables_routed.py",
                                           "experiments/decision_grade/model_adapter.py")},
            "contexts": list(contexts),
            "depths": list(depths),
            "needles": list(needles),
            "conditions": list(conditions),
            "trials_per_context_condition": len(depths) * len(needles),
            "distractors": 6,
            "hard_filler": False,
            "confusable_decoys": True,
            "fixed_retention": float(args.fixed_retention),
            "score_queries": int(args.score_queries),
        },
    }
    write_or_validate_manifest(out / "manifest.json", manifest, resume=args.resume)
    store = JsonlStore(
        out / "niah_long_context_raw.jsonl",
        key_fields=("context", "depth", "needle", "condition", "protocol_version"),
        resume=args.resume,
    )
    session_started = time.perf_counter()
    tracker = RuntimeTracker(
        out / "runtime.json", preset=PROTOCOL_VERSION, expected=len(expected),
        initial_completed=len(store.records()),
        session_started_monotonic=session_started,
        run_started_at=datetime.now(timezone.utc).isoformat(),
    )
    model, tokenizer = load_local_model(
        args.model_path, dtype=args.dtype, device=args.device, **placement_kwargs(args)
    )
    atomic_write_json(out / "placement.json", {"device_map": getattr(model, "hf_device_map", None),
                                              "memory_after_loading": memory_snapshot(model)})
    completed = len(store.records())
    with generation_memory(model):
        for context in contexts:
            for depth in depths:
                for needle in needles:
                    context_ids, expected_answer = _build_niah_prompt(
                        tokenizer, target_len=context, needle_val=needle,
                        depth=depth, device=input_device(model),
                        n_decoys=6, hard_filler=False, confusable_decoys=True,
                    )
                    for condition in conditions:
                        key = {
                            "context": context, "depth": depth, "needle": needle,
                            "condition": condition,
                            "protocol_version": PROTOCOL_VERSION,
                        }
                        if store.contains(key):
                            continue
                        method, target = condition_configuration(
                            condition, context,
                            fixed_retention=args.fixed_retention,
                            protected_tokens=args.protected_tokens,
                        )
                        metadata = configure_method(
                            model, method, target, score_queries=args.score_queries,
                            collect_budget_diagnostics=(condition == "carvekv_adaptive"),
                        )
                        reset_cuda_peaks(model)
                        started = time.perf_counter()
                        try:
                            prediction = _niah_generate_details(
                                model, tokenizer, context_ids, expected_answer,
                                max_new=args.max_new_tokens,
                            )
                            synchronize_devices(model)
                            elapsed = time.perf_counter() - started
                            stats = model.get_last_eviction_stats()
                            if target is not None:
                                assert_matched_budget(stats, target)
                            lengths = stats.get("final_cache_lengths", [])
                            if not lengths or len(set(lengths)) != 1:
                                raise AssertionError(
                                    f"inconsistent prefill cache lengths: {lengths}"
                                )
                            physical = int(lengths[0])
                            store.append({
                                **key,
                                "model_method": method,
                                "expected_answer": expected_answer,
                                **prediction,
                                "physical_cache_tokens": physical,
                                "physical_retention": physical / context,
                                "target_cache_entries": target,
                                "adaptive_budget": stats.get("adaptive_budget"),
                                "router": stats.get("router"),
                                "runtime_seconds": elapsed,
                                "cuda_memory": memory_snapshot(model),
                                "method_metadata": metadata,
                            })
                        finally:
                            model.clear_eviction_experiment_state()
                        completed += 1
                        runtime = tracker.update(completed)
                        if completed == len(expected) or completed % max(1, len(expected) // 100) == 0:
                            remaining = runtime["projected_remaining_seconds"]
                            remaining_text = "unknown" if remaining is None else f"{remaining / 3600:.2f}h"
                            print(
                                f"Long-context NIAH {completed}/{len(expected)}; "
                                f"remaining={remaining_text}", flush=True,
                            )
                    del context_ids
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
    rows = store.records()
    validate_grid(rows, expected)
    summary = summarize_niah_rows(rows)
    _write_csv(out / "table_niah_long_context.csv", summary)
    atomic_write_json(out / "summary.json", {"protocol": manifest["protocol"], "rows": summary})
    atomic_write_json(out / "paper_numbers.json", {
        "niah_long_context": {
            f"{row['condition']}@{row['context']}": row for row in summary
        }
    })
    _write_plot(out / "fig_niah_by_context.pdf", summary, conditions)
    tracker.update(len(rows), finished=True)
    atomic_write_json(out / "status.json", {
        "complete": True, "expected_records": len(expected), "observed_records": len(rows),
    })
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    add_model_parallel_arguments(parser)
    parser.add_argument("--contexts", type=int, nargs="+", default=None)
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=None)
    parser.add_argument("--trials-per-depth", type=int, choices=range(1, 21), default=20)
    parser.add_argument("--fixed-retention", type=float, default=0.60)
    parser.add_argument("--protected-tokens", type=int, default=20)
    parser.add_argument("--score-queries", type=int, default=512)
    parser.add_argument("--max-new-tokens", type=int, default=20)
    return parser


if __name__ == "__main__":
    raise SystemExit(run(build_parser().parse_args()))
