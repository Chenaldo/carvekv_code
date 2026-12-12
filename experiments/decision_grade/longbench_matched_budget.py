"""Matched-physical-budget quality evaluation on a declared LongBench subset."""

from __future__ import annotations

import argparse
import csv
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

from .common import (JsonlStore, RuntimeTracker, add_common_arguments,
                     atomic_write_json, collect_environment, failure_counts,
                     load_local_model, record_failure, seed_everything, set_hf_endpoint,
                     write_or_validate_manifest)
from .datasets import (load_longbench_records, middle_truncate,
                       resolve_longbench_manifest)
from .longbench_metrics import score_example
from .model_adapter import METHODS, assert_matched_budget, configure_method, target_cache_entries
from .protocols import protocol_metadata, resolve_protocol

CONFIG = Path(__file__).with_name("configs") / "longbench_tasks.json"


def _task_count_name(count):
    return {6: "six", 8: "eight"}.get(int(count), str(int(count)))


def deterministic_generation_kwargs(input_ids, *, eos_token_id, max_new_tokens):
    """Build explicit greedy-generation inputs independent of checkpoint defaults."""
    return {
        "attention_mask": torch.ones_like(input_ids),
        "max_new_tokens": int(max_new_tokens),
        "do_sample": False,
        "use_cache": True,
        "pad_token_id": eos_token_id,
        "temperature": 1.0,
        "top_p": 1.0,
    }


def subset_label(protocol):
    task_count = len(protocol.tasks)
    count_name = _task_count_name(task_count)
    if protocol.samples_per_task is None:
        base = f"LongBench {count_name}-task subset (complete task splits)"
    else:
        base = (
            f"Stratified LongBench {count_name}-task subset "
            f"({protocol.samples_per_task} examples per task)"
        )
    return f"{base}; {protocol.max_context_tokens}-token cap"


def validate_longbench_grid(records, selected, methods):
    expected = {(task, str(row.get("_id", index)), method)
                for task, samples in selected.items()
                for index, row in enumerate(samples) for method in methods}
    observed = [(row["task"], str(row["sample_id"]), row["method"]) for row in records]
    if len(observed) != len(set(observed)):
        raise RuntimeError("duplicate LongBench prediction keys")
    missing, extra = expected - set(observed), set(observed) - expected
    if missing or extra:
        raise RuntimeError(f"incomplete LongBench grid: missing={len(missing)}, extra={len(extra)}")
    return len(expected)


def _read_records(out, tasks, methods):
    records = []
    for method in methods:
        for task in tasks:
            path = out / "predictions" / method / f"{task}.jsonl"
            if path.exists():
                records.extend(json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    return records


def run(args):
    session_started = time.perf_counter()
    run_started_at = datetime.now(timezone.utc).isoformat()
    set_hf_endpoint(args.hf_endpoint)
    seed_everything(args.seed)
    protocol = resolve_protocol("longbench", smoke=args.smoke_test,
                                calibration=args.calibration, full_scale=args.full_scale,
                                review_scale=args.review_scale)
    if args.tasks is not None and tuple(args.tasks) != protocol.tasks:
        raise ValueError(f"--tasks conflicts with preset {protocol.preset}")
    if args.methods is not None and tuple(args.methods) != protocol.methods:
        raise ValueError(f"--methods conflicts with preset {protocol.preset}")
    if args.max_context is not None and args.max_context != protocol.max_context_tokens:
        raise ValueError(
            f"--max-context conflicts with preset {protocol.preset}; "
            f"expected {protocol.max_context_tokens}"
        )
    tasks, methods = list(protocol.tasks), list(protocol.methods)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    records_by_task = {task: load_longbench_records(task) for task in tasks}
    selected, sample_manifest = resolve_longbench_manifest(
        records_by_task, out / "longbench_samples.json",
        count=protocol.samples_per_task, seed=args.seed, resume=args.resume,
    )
    expected = sum(len(rows) for rows in selected.values()) * len(methods)
    resolved = {**protocol_metadata(
                    protocol, seed=args.seed, retained_ratio=args.retained_ratio,
                    sample_selection=sample_manifest["selection"]),
                "expected_records": expected,
                "label": subset_label(protocol)}
    write_or_validate_manifest(
        out / "manifest.json",
        {**collect_environment(args.model_path), "parameters": vars(args),
         "suite": subset_label(protocol), "protocol": resolved},
        resume=args.resume,
    )
    existing = len(_read_records(out, tasks, methods))
    tracker = RuntimeTracker(out / "runtime.json", preset=protocol.preset,
                             expected=expected, initial_completed=existing,
                             session_started_monotonic=session_started,
                             run_started_at=run_started_at)
    model, tokenizer = load_local_model(args.model_path, dtype=args.dtype, device=args.device)
    completed = existing
    strata = {(row["task"], row["_id"]): row["stratum"]
              for row in sample_manifest["samples"]}

    for task in tasks:
        for method in methods:
            store = JsonlStore(out / "predictions" / method / f"{task}.jsonl",
                               key_fields=("sample_id", "method"), resume=args.resume)
            for index, row in enumerate(selected[task]):
                sample_id = str(row.get("_id", index))
                if store.contains({"sample_id": sample_id, "method": method}):
                    continue
                prompt = cfg[task]["prompt"].format(context=row["context"], input=row["input"])
                ids = middle_truncate(
                    tokenizer.encode(prompt, add_special_tokens=True),
                    protocol.max_context_tokens,
                )
                target = target_cache_entries(len(ids), args.retained_ratio, protected=20)
                configure_method(model, method, None if method == "full_cache" else target,
                                 args.score_queries)
                input_ids = torch.tensor([ids], device=args.device)
                started = time.perf_counter()
                try:
                    with torch.inference_mode():
                        generated = model.generate(
                            input_ids,
                            **deterministic_generation_kwargs(
                                input_ids,
                                eos_token_id=tokenizer.eos_token_id,
                                max_new_tokens=(
                                    16 if protocol.preset == "smoke"
                                    else cfg[task]["max_gen"]
                                ),
                            ),
                        )
                except Exception as exc:
                    record_failure(out / "failures.jsonl",
                                   key={"task": task, "sample_id": sample_id, "method": method},
                                   exc=exc)
                    model.clear_eviction_experiment_state()
                    torch.cuda.empty_cache()
                    raise
                elapsed = time.perf_counter() - started
                stats = model.get_last_eviction_stats()
                if method != "full_cache":
                    assert_matched_budget(stats, target)
                prediction = tokenizer.decode(generated[0, len(ids):], skip_special_tokens=True)
                store.append({
                    "sample_id": sample_id, "method": method, "task": task,
                    "category": cfg[task]["category"], "stratum": strata[(task, sample_id)],
                    "prediction": prediction, "answers": list(row["answers"]),
                    "score": score_example(task, prediction, row["answers"]),
                    "original_length": int(row.get("length", len(ids))),
                    "effective_tokens": len(ids),
                    "target_cache_entries": None if method == "full_cache" else target,
                    "final_cache_lengths": stats["final_cache_lengths"],
                    "runtime_seconds": elapsed,
                })
                completed += 1
                runtime = tracker.update(completed)
                if completed == expected or completed % max(1, expected // 100) == 0:
                    remaining = runtime["projected_remaining_seconds"]
                    remaining_text = "unknown" if remaining is None else f"{remaining / 3600:.2f}h"
                    print(f"LongBench {completed}/{expected}; elapsed={runtime['elapsed_wall_seconds']/3600:.2f}h; remaining={remaining_text}", flush=True)
                model.clear_eviction_experiment_state()

    all_records = _read_records(out, tasks, methods)
    validate_longbench_grid(all_records, selected, methods)
    tracker.update(len(all_records), finished=True)
    failures = failure_counts(
        out / "failures.jsonl",
        key_fields=("task", "sample_id", "method"),
        successful_keys={
            (row["task"], str(row["sample_id"]), row["method"])
            for row in all_records
        },
    )
    summarize(out, methods, tasks, cfg, {**resolved, "observed_valid_records": len(all_records), **failures})


def summarize(out, methods, tasks, cfg, protocol=None):
    aggregate_scope = f"{_task_count_name(len(tasks))}_task_macro"
    rows = []
    for method in methods:
        task_scores, category_scores = [], {}
        for task in tasks:
            path = out / "predictions" / method / f"{task}.jsonl"
            records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
            value = sum(row["score"] for row in records) / len(records)
            task_scores.append(value)
            category_scores.setdefault(cfg[task]["category"], []).append(value)
            rows.append({"method": method, "scope": task, "category": cfg[task]["category"],
                         "score": value, "samples": len(records), "budget_violations": 0})
        for category, values in sorted(category_scores.items()):
            rows.append({"method": method, "scope": f"{category}_macro", "category": category,
                         "score": sum(values) / len(values), "samples": "", "budget_violations": 0})
        rows.append({"method": method, "scope": aggregate_scope, "category": "overall",
                     "score": sum(task_scores) / len(task_scores), "samples": "", "budget_violations": 0})
    atomic_write_json(out / "scores.json", {"protocol": protocol or {}, "rows": rows})
    with (out / "scores.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    macro = [row for row in rows if row["scope"] == aggregate_scope]
    label = (protocol or {}).get("label", "LongBench eight-task subset")
    lines = ["\\begin{tabular}{lr}",
             f"\\multicolumn{{2}}{{c}}{{{label}}} \\\\",
             "Method & Macro \\\\", "\\hline"]
    lines.extend(f"{row['method'].replace('_', '-')} & {row['score']:.2f} \\\\" for row in macro)
    lines.append("\\end{tabular}")
    (out / "scores.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_parser():
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser, include_review_scale=True)
    parser.add_argument("--tasks", nargs="+", choices=cfg.keys(), default=None)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=None)
    parser.add_argument("--retained-ratio", type=float, default=.60)
    parser.add_argument("--max-context", type=int, default=None)
    parser.add_argument("--score-queries", type=int, default=512)
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
