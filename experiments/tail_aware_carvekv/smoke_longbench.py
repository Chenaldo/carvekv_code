"""Bounded, resumable LongBench evaluation for Tail-Aware CarveKV."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import torch

from experiments.decision_grade.common import (
    JsonlStore,
    atomic_write_json,
    load_local_model,
    seed_everything,
    set_hf_endpoint,
)
from experiments.decision_grade.datasets import (
    load_longbench_records,
    middle_truncate,
    resolve_longbench_manifest,
)
from experiments.decision_grade.longbench_metrics import score_example
from experiments.decision_grade.model_adapter import (
    METHODS as AVAILABLE_METHODS,
    assert_matched_budget,
    configure_method,
    target_cache_entries,
)
from experiments.tail_aware_carvekv.protocol import (
    METHODS,
    TASKS,
    SmokeProtocol,
    exclusion_ids_from_manifest,
    filter_excluded_records,
    session_limit_reached,
)


CONFIG = (
    Path(__file__).parents[1]
    / "decision_grade"
    / "configs"
    / "longbench_tasks.json"
)


def _load_records(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _record_key(row: dict) -> tuple[str, str, str]:
    return row["task"], str(row["sample_id"]), row["method"]


def _write_summary(
    output_dir: Path,
    records: list[dict],
    expected: set[tuple],
    *,
    tasks: tuple[str, ...],
    methods: tuple[str, ...],
) -> None:
    observed = {_record_key(row) for row in records}
    task_scores: dict[str, dict[str, float]] = {}
    for method in methods:
        task_scores[method] = {}
        for task in tasks:
            values = [
                float(row["score"])
                for row in records
                if row["method"] == method and row["task"] == task
            ]
            if values:
                task_scores[method][task] = sum(values) / len(values)

    macros = {
        method: sum(scores.values()) / len(scores)
        for method, scores in task_scores.items()
        if len(scores) == len(tasks)
    }
    summary = {
        "complete": observed == expected,
        "expected_records": len(expected),
        "observed_records": len(observed),
        "missing_records": len(expected - observed),
        "task_scores": task_scores,
        "macro_scores": macros,
    }
    atomic_write_json(output_dir / "summary.json", summary)

    lines = [
        "# Tail-Aware CarveKV LongBench result",
        "",
        f"Complete: {summary['complete']} ({len(observed)}/{len(expected)})",
        "",
        "| Method | Macro |",
        "|---|---:|",
    ]
    for method in methods:
        value = macros.get(method)
        lines.append(f"| {method} | {'-' if value is None else f'{value:.3f}'} |")
    (output_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    table_rows = []
    for method in methods:
        for task in tasks:
            if task in task_scores[method]:
                table_rows.append({
                    "method": method,
                    "scope": task,
                    "score": task_scores[method][task],
                    "samples": sum(
                        row["method"] == method and row["task"] == task
                        for row in records
                    ),
                })
        table_rows.append({
            "method": method,
            "scope": "macro",
            "score": macros.get(method, ""),
            "samples": "",
        })
    with (output_dir / "table_longbench_expanded.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=table_rows[0].keys())
        writer.writeheader()
        writer.writerows(table_rows)
    atomic_write_json(output_dir / "paper_numbers.json", {
        "longbench": {
            "complete": summary["complete"],
            "task_scores": task_scores,
            "macro_scores": macros,
        }
    })


def _build_expected(
    selected: dict[str, list[dict]], methods: tuple[str, ...]
) -> set[tuple[str, str, str]]:
    return {
        (task, str(row.get("_id", index)), method)
        for task, rows in selected.items()
        for index, row in enumerate(rows)
        for method in methods
    }


def resolve_run_protocol(args: argparse.Namespace) -> SmokeProtocol:
    samples = None if args.all_samples else int(args.samples_per_task)
    tasks = tuple(args.tasks) if args.tasks is not None else TASKS
    methods = tuple(args.methods) if args.methods is not None else METHODS
    return SmokeProtocol(
        samples_per_task=samples,
        max_context_tokens=int(args.max_context_tokens),
        tasks=tasks,
        methods=methods,
    )


def run(args: argparse.Namespace) -> int:
    session_started = time.perf_counter()
    protocol = resolve_run_protocol(args)
    tasks = tuple(protocol.tasks)
    methods = tuple(protocol.methods)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    result_path = output_dir / "predictions.jsonl"

    set_hf_endpoint(args.hf_endpoint)
    seed_everything(args.seed)
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    records_by_task = {task: load_longbench_records(task) for task in tasks}
    excluded_ids = None
    if args.exclude_samples_json is not None:
        exclusion_path = Path(args.exclude_samples_json)
        exclusion_manifest = json.loads(exclusion_path.read_text(encoding="utf-8"))
        excluded_ids = exclusion_ids_from_manifest(exclusion_manifest, tasks)
        records_by_task = filter_excluded_records(records_by_task, excluded_ids)
    selected, sample_manifest = resolve_longbench_manifest(
        records_by_task,
        output_dir / "samples.json",
        count=protocol.samples_per_task,
        seed=args.seed,
        resume=args.resume,
    )
    expected = _build_expected(selected, methods)
    run_config = {
        "tasks": list(tasks),
        "methods": list(methods),
        "samples_per_task": protocol.samples_per_task,
        "max_context_tokens": protocol.max_context_tokens,
        "retained_ratio": args.retained_ratio,
        "score_queries": args.score_queries,
        "seed": args.seed,
        "sample_selection": sample_manifest["selection"],
    }
    if excluded_ids is not None:
        run_config["excluded_sample_ids"] = {
            task: sorted(ids) for task, ids in excluded_ids.items()
        }
    manifest_path = output_dir / "manifest.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous != run_config:
            raise ValueError("existing output directory uses a different LongBench configuration")
    else:
        atomic_write_json(manifest_path, run_config)

    store = JsonlStore(
        result_path,
        key_fields=("task", "sample_id", "method"),
        resume=args.resume,
    )
    already_done = {_record_key(row) for row in store.records()}
    remaining = expected - already_done
    if not remaining:
        _write_summary(
            output_dir, store.records(), expected, tasks=tasks, methods=methods
        )
        print(
            f"LongBench run is already complete: {len(expected)}/{len(expected)} records.",
            flush=True,
        )
        return 0

    model, tokenizer = load_local_model(
        args.model_path,
        dtype=args.dtype,
        device=args.device,
    )
    strata = {
        (row["task"], str(row["_id"])): row["stratum"]
        for row in sample_manifest["samples"]
    }
    completed = len(already_done)
    timed_out = False

    for task in tasks:
        for index, row in enumerate(selected[task]):
            sample_id = str(row.get("_id", index))
            prompt = config[task]["prompt"].format(
                context=row["context"], input=row["input"]
            )
            token_ids = middle_truncate(
                tokenizer.encode(prompt, add_special_tokens=True),
                protocol.max_context_tokens,
            )
            target = target_cache_entries(
                len(token_ids), args.retained_ratio, protected=20
            )

            for method in methods:
                key = (task, sample_id, method)
                if key not in remaining:
                    continue
                if session_limit_reached(
                    session_started, time.perf_counter(), args.max_runtime_minutes
                ):
                    timed_out = True
                    break

                metadata = configure_method(
                    model,
                    method,
                    None if method == "full_cache" else target,
                    score_queries=args.score_queries,
                )
                input_ids = torch.tensor([token_ids], device=args.device)
                attention_mask = torch.ones_like(input_ids)
                started = time.perf_counter()
                try:
                    with torch.inference_mode():
                        generated = model.generate(
                            input_ids,
                            attention_mask=attention_mask,
                            max_new_tokens=int(config[task]["max_gen"]),
                            do_sample=False,
                            use_cache=True,
                            pad_token_id=tokenizer.eos_token_id,
                            temperature=1.0,
                            top_p=1.0,
                        )
                    stats = model.get_last_eviction_stats()
                    if method != "full_cache":
                        assert_matched_budget(stats, target)
                    prediction = tokenizer.decode(
                        generated[0, len(token_ids):], skip_special_tokens=True
                    )
                    store.append({
                        "task": task,
                        "sample_id": sample_id,
                        "stratum": strata[(task, sample_id)],
                        "method": method,
                        "prediction": prediction,
                        "answers": list(row["answers"]),
                        "score": score_example(task, prediction, row["answers"]),
                        "effective_tokens": len(token_ids),
                        "target_cache_entries": None if method == "full_cache" else target,
                        "final_cache_lengths": stats["final_cache_lengths"],
                        "router_stats": stats.get("router"),
                        "runtime_seconds": time.perf_counter() - started,
                        "method_metadata": metadata,
                    })
                    completed += 1
                    print(
                        f"LongBench {completed}/{len(expected)} "
                        f"{task} {method}; "
                        f"session={(time.perf_counter() - session_started) / 60:.1f} min",
                        flush=True,
                    )
                finally:
                    model.clear_eviction_experiment_state()
                    del input_ids, attention_mask
            if timed_out:
                break
        if timed_out:
            break

    records = store.records()
    _write_summary(output_dir, records, expected, tasks=tasks, methods=methods)
    observed = {_record_key(row) for row in records}
    status = {
        "status": "complete" if observed == expected else "time_limit" if timed_out else "incomplete",
        "complete": observed == expected,
        "expected_records": len(expected),
        "observed_records": len(observed),
        "missing_records": len(expected - observed),
        "session_minutes": (time.perf_counter() - session_started) / 60.0,
    }
    atomic_write_json(output_dir / "status.json", status)
    print(json.dumps(status, ensure_ascii=False), flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default=".")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--samples-per-task", type=int, default=4)
    parser.add_argument("--all-samples", action="store_true")
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=None)
    parser.add_argument("--methods", nargs="+", choices=AVAILABLE_METHODS, default=None)
    parser.add_argument("--max-context-tokens", type=int, default=8192)
    parser.add_argument("--exclude-samples-json", default=None)
    parser.add_argument("--retained-ratio", type=float, default=0.60)
    parser.add_argument("--score-queries", type=int, default=512)
    parser.add_argument("--max-runtime-minutes", type=float, default=90.0)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--hf-endpoint", default=None)
    return parser


if __name__ == "__main__":
    raise SystemExit(run(build_parser().parse_args()))
