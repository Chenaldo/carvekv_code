"""Frozen-sample rebuttal ablations, baselines and long-context quality runs.

Prepare once, then run disjoint method groups against the same samples.json.
Old prediction files are never silently imported across source snapshots.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np

from .common import (JsonlStore, RuntimeTracker, atomic_write_json,
                     collect_environment, record_failure, seed_everything,
                     set_hf_endpoint, load_local_model)
from .datasets import load_longbench_records, stratified_longbench_sample
from .model_adapter import METHODS, configure_method, assert_matched_budget, target_cache_entries
from .multigpu import (add_model_parallel_arguments, placement_kwargs, input_device,
                       reset_cuda_peaks, synchronize_devices, memory_snapshot)
from .longbench_metrics import score_example
from experiments.tail_aware_carvekv.protocol import TASKS
from experiments.tail_aware_carvekv.smoke_longbench import CONFIG, middle_truncate

ROOT = Path(__file__).resolve().parents[2]
VERSION = "rebuttal_longbench_v1"
ABLATIONS = ("routed_global_only", "routed_fixed_quota", "routed_rank_mean",
             "routed_single_l16", "routed_no_pooling")
ANCHORS = ("full_cache", "effective_support_routed", "routed_tail_only", "snapkv_mla_adapted")
BASELINES = ("snapkv_mla_smoothed", "h2o_mla_adapted")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def file_hash(path):
    checksum = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def tokenizer_identity(model_path):
    return {name: file_hash(Path(model_path) / name) for name in
            ("tokenizer.json", "tokenizer_config.json", "config.json")}


def check_identity(path, identity):
    path = Path(path)
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != identity:
            raise ValueError(f"different protocol/source in {path}; use a new directory")
    else:
        atomic_write_json(path, identity)


def select_samples(records_by_task, tokenizer, config, *, count, seed,
                   contexts, min_tokens=0, source=None):
    if count < 1 or not contexts or min(contexts) < 1:
        raise ValueError("positive sample counts and contexts are required")
    selected = []
    for task_index, (task, records) in enumerate(records_by_task.items()):
        by_id = {str(r.get("_id", i)): r for i, r in enumerate(records)}
        if len(by_id) != len(records):
            raise ValueError(f"duplicate source IDs in {task}")
        source_rows = None if source is None else [r for r in source if r["task"] == task]
        if source_rows is not None:
            if not source_rows or len({str(r["_id"]) for r in source_rows}) != len(source_rows):
                raise ValueError(f"missing or duplicate source manifest IDs for {task}")
            if any(str(r["_id"]) not in by_id for r in source_rows):
                raise ValueError(f"source manifest ID missing from {task}")
            pool_ids = [str(r["_id"]) for r in source_rows]
        else:
            pool_ids = list(by_id)
        # Long-context eligibility uses this checkpoint's actual tokenizer.
        # No repetition, padding, or reliance on LongBench's length metadata.
        prepared = {}
        for sample_id in pool_ids:
            row = by_id[sample_id]
            prompt = config[task]["prompt"].format(context=row["context"], input=row["input"])
            ids = tokenizer.encode(prompt, add_special_tokens=True)
            if len(ids) < min_tokens:
                continue
            prepared[sample_id] = {
                "task": task, "sample_id": sample_id, "_id": sample_id,
                "length": len(ids), "original_tokens": len(ids),
                "token_ids": middle_truncate(ids, max(contexts)),
                "answers": list(row["answers"]), "max_new_tokens": int(config[task]["max_gen"]),
            }
        if source_rows is None:
            chosen, strata = stratified_longbench_sample(
                list(prepared.values()), count=count, seed=seed + task_index * 10007)
            strata_by_id = {r["_id"]: r["stratum"] for r in strata}
        else:
            if count % 4:
                raise ValueError("source subset count must be divisible by four")
            chosen, strata_by_id = [], {}
            for stratum in range(4):
                members = sorted(str(r["_id"]) for r in source_rows
                                 if r["stratum"] == stratum and str(r["_id"]) in prepared)
                if len(members) < count // 4:
                    raise ValueError(f"{task} stratum {stratum} requires {count // 4} eligible records")
                rng = random.Random(seed + task_index * 10007 + stratum * 1009)
                for sample_id in rng.sample(members, count // 4):
                    chosen.append(prepared[sample_id])
                    strata_by_id[sample_id] = stratum
        for row in sorted(chosen, key=lambda r: r["sample_id"]):
            selected.append({**row, "stratum": strata_by_id[row["sample_id"]]})
    return selected


def record_key(row):
    return row["task"], str(row["sample_id"]), int(row["context"]), row["method"]


def validate_records(rows, samples, contexts, methods):
    expected = {(r["task"], str(r["sample_id"]), c, m)
                for r in samples for c in contexts for m in methods}
    if len(expected) != len(samples) * len(contexts) * len(methods):
        raise ValueError("duplicate samples, contexts or methods")
    keys = [record_key(r) for r in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate prediction keys")
    if set(keys) - expected:
        raise ValueError("unexpected prediction keys")
    budgets = {}
    for row in rows:
        if not np.isfinite(float(row["score"])):
            raise ValueError("non-finite score")
        if row["method"] == "full_cache":
            continue
        key = record_key(row)[:3]
        value = int(row["physical_cache_bytes"])
        if value <= 0 or (key in budgets and budgets[key] != value):
            raise ValueError("compressed physical cache bytes differ")
        budgets[key] = value
    return set(keys) == expected


def summarize(rows, samples, contexts, methods, bootstrap_samples=2000):
    complete = validate_records(rows, samples, contexts, methods)
    tasks = sorted({r["task"] for r in samples})
    table, paired = [], []
    lookup = {record_key(r): r for r in rows}
    for context in contexts:
        for method in methods:
            task_means = []
            for task in tasks:
                group = [r for r in rows if r["task"] == task and r["context"] == context and r["method"] == method]
                if group:
                    mean = float(np.mean([r["score"] for r in group]))
                    task_means.append(mean)
                    table.append(dict(context=context, method=method, task=task,
                                      score=mean, samples=len(group)))
            # Partial results remain explicitly partial; no partial macro.
            if complete:
                table.append(dict(context=context, method=method, task="macro",
                                  score=float(np.mean(task_means)), samples=sum(
                                      r["context"] == context and r["method"] == method for r in rows)))
            if method == "effective_support_routed":
                continue
            deltas = []
            for task in tasks:
                values = []
                for sample in samples:
                    if sample["task"] != task:
                        continue
                    key = (task, str(sample["sample_id"]), context)
                    a, b = lookup.get((*key, method)), lookup.get((*key, "effective_support_routed"))
                    if a is not None and b is not None:
                        values.append(float(a["score"]) - float(b["score"]))
                if values:
                    deltas.append(np.asarray(values))
            if complete and len(deltas) == len(tasks):
                rng = np.random.default_rng(2027)
                boot = np.mean([rng.choice(v, (bootstrap_samples, len(v))).mean(axis=1)
                                for v in deltas], axis=0)
                paired.append(dict(context=context, method=method,
                                   delta_vs_routed=float(np.mean([v.mean() for v in deltas])),
                                   ci95=list(map(float, np.quantile(boot, [.025, .975]))),
                                   estimator="fixed_task_macro_paired_bootstrap"))
    return dict(complete=complete, expected_records=len(samples) * len(contexts) * len(methods),
                observed_records=len(rows), table=table, paired_deltas=paired)


def prepare(args):
    from transformers import AutoTokenizer
    set_hf_endpoint(args.hf_endpoint)
    destination = Path(args.output_dir) / "samples.json"
    identity = dict(version=VERSION, tasks=args.tasks, contexts=args.contexts,
                    count=args.samples_per_task, min_tokens=args.min_input_tokens,
                    seed=args.seed, tokenizer=tokenizer_identity(args.model_path),
                    task_config_sha=file_hash(CONFIG), source={str(Path(p).resolve()): file_hash(p)
                                                              for p in args.source_samples})
    identity["longbench_archive_sha256"] = file_hash(args.longbench_archive) if args.longbench_archive else None
    if args.min_input_tokens and args.min_input_tokens < max(args.contexts):
        raise ValueError("long-context eligibility must cover the largest context")
    if destination.exists():
        previous = json.loads(destination.read_text(encoding="utf-8"))
        if previous["identity"] != identity or previous["samples_sha"] != digest(previous["samples"]):
            raise ValueError("different or corrupted samples; use a new output directory")
        print(f"Frozen samples already exist: {destination}")
        return 0
    source = None
    if args.source_samples:
        source = [row for p in args.source_samples
                  for row in json.loads(Path(p).read_text(encoding="utf-8"))["samples"]]
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    samples = select_samples({t: load_longbench_records(t, archive_path=args.longbench_archive) for t in args.tasks}, tokenizer,
                             json.loads(CONFIG.read_text(encoding="utf-8")),
                             count=args.samples_per_task, seed=args.seed, contexts=args.contexts,
                             min_tokens=args.min_input_tokens, source=source)
    atomic_write_json(destination, dict(identity=identity, samples=samples, samples_sha=digest(samples)))
    print(f"Prepared {len(samples)} samples: {destination}", flush=True)
    return 0


@contextmanager
def generation_memory(model):
    from experiments.paper_tables_routed import _lazy_prefill_causal_mask
    # Generation consumes only final-position logits. Avoid [S, vocabulary]
    # projection for long prefill, equally for every evaluated policy.
    hook = model.lm_head.register_forward_pre_hook(lambda module, inputs: (inputs[0][:, -1:, :],))
    try:
        with _lazy_prefill_causal_mask(model):
            yield
    finally:
        hook.remove()


def run(args):
    import torch
    set_hf_endpoint(args.hf_endpoint)
    seed_everything(args.seed)
    frozen = json.loads(Path(args.samples_json).read_text(encoding="utf-8"))
    samples = frozen["samples"]
    if digest(samples) != frozen["samples_sha"]:
        raise ValueError("corrupted frozen samples")
    if tokenizer_identity(args.model_path) != frozen["identity"]["tokenizer"]:
        raise ValueError("frozen samples use a different tokenizer/model config")
    contexts = frozen["identity"]["contexts"]
    methods = args.methods
    if args.max_new_records < 0 or args.max_samples_per_task < 0:
        raise ValueError("record/sample limits must be non-negative")
    source_paths = ("modeling_deepseek.py", "configuration_deepseek.py",
                    "experiments/decision_grade/model_adapter.py",
                    "experiments/decision_grade/rebuttal_longbench.py",
                    "experiments/decision_grade/common.py",
                    "experiments/decision_grade/datasets.py",
                    "experiments/decision_grade/multigpu.py",
                    "experiments/decision_grade/longbench_metrics.py",
                    "experiments/paper_tables_routed.py")
    identity = dict(version=VERSION, samples_sha=frozen["samples_sha"], methods=methods,
                    contexts=contexts, retained_ratio=args.retained_ratio,
                    score_queries=args.score_queries, dtype=args.dtype, seed=args.seed,
                    model_path=str(Path(args.model_path).resolve()), device=args.device,
                    placement=placement_kwargs(args),
                    source_sha={p: file_hash(ROOT / p) for p in source_paths},
                    model_index_sha=file_hash(Path(args.model_path) / "model.safetensors.index.json"),
                    generation="greedy_task_max_tokens_lazy_mask_last_logits")
    out = Path(args.output_dir)
    check_identity(out / "manifest.json", identity)
    store = JsonlStore(out / "predictions.jsonl", key_fields=("task", "sample_id", "context", "method"))
    rows = store.records()
    complete = validate_records(rows, samples, contexts, methods)
    tracker = RuntimeTracker(out / "runtime.json", preset=VERSION,
                             expected=len(samples) * len(contexts) * len(methods),
                             initial_completed=len(rows))
    if not complete:
        model, tokenizer = load_local_model(args.model_path, dtype=args.dtype, device=args.device,
                                            **placement_kwargs(args))
        atomic_write_json(out / f"environment_{time.time_ns()}.json", {
            **collect_environment(args.model_path), "device_map": getattr(model, "hf_device_map", None),
            "memory_after_loading": memory_snapshot(model)})
        layers = len(model.model.layers)
        if layers != 27 or model.config.kv_lora_rank != 512:
            raise ValueError("this frozen protocol requires DeepSeek-Coder-V2-Lite (27 layers, rank 512)")
        new_records = 0
        task_counts = {}
        with generation_memory(model):
            for sample in samples:
                task_counts[sample["task"]] = task_counts.get(sample["task"], 0) + 1
                if args.max_samples_per_task and task_counts[sample["task"]] > args.max_samples_per_task:
                    continue
                for context in contexts:
                    ids = middle_truncate(sample["token_ids"], context)
                    target = target_cache_entries(len(ids), args.retained_ratio, protected=20)
                    for method in methods:
                        key = dict(task=sample["task"], sample_id=sample["sample_id"], context=context, method=method)
                        if store.contains(key):
                            continue
                        metadata = configure_method(model, method, None if method == "full_cache" else target,
                                                    score_queries=args.score_queries)
                        captured = {}

                        def capture_prefill(module, inputs, output):
                            if captured:
                                return
                            from modeling_deepseek import _cache_get_layer
                            cache = output.past_key_values
                            tracks = [_cache_get_layer(cache, i) for i in range(layers)]
                            lengths = [int(latent.shape[-2]) for latent, rope in tracks]
                            expected_length = len(ids) if method == "full_cache" else target
                            if lengths != [expected_length] * layers:
                                raise ValueError("prefill cache did not meet the exact per-layer target")
                            captured["bytes"] = sum(t.numel() * t.element_size() for pair in tracks for t in pair)

                        capture_hook = model.model.register_forward_hook(capture_prefill)
                        try:
                            input_ids = torch.tensor([ids], dtype=torch.long, device=input_device(model))
                            reset_cuda_peaks(model)
                            started = time.perf_counter()
                            with torch.inference_mode():
                                output = model.generate(input_ids, attention_mask=torch.ones_like(input_ids),
                                                        max_new_tokens=sample["max_new_tokens"], do_sample=False,
                                                        num_beams=1, use_cache=True, pad_token_id=tokenizer.eos_token_id)
                            synchronize_devices(model)
                            elapsed = time.perf_counter() - started
                            stats = model.get_last_eviction_stats()
                            if method != "full_cache":
                                assert_matched_budget(stats, target)
                            entries = len(ids) if method == "full_cache" else target
                            # Measure actual prompt-cache tensors before decode appends.
                            cache_bytes = captured["bytes"]
                            prediction = tokenizer.decode(output[0, len(ids):], skip_special_tokens=True)
                            store.append({**key, "prediction": prediction, "answers": sample["answers"],
                                          "score": score_example(sample["task"], prediction, sample["answers"]),
                                          "effective_tokens": len(ids), "original_tokens": sample["original_tokens"],
                                          "stratum": sample["stratum"], "target_cache_entries": entries,
                                          "physical_cache_bytes": cache_bytes, "runtime_seconds": elapsed,
                                          "cuda_memory": memory_snapshot(model),
                                          "generated_tokens": int(output.shape[1]) - len(ids),
                                          "method_metadata": metadata, "eviction_stats": stats})
                            rows = store.records()
                            tracker.update(len(rows))
                            print(f"{len(rows)}/{tracker.expected} {key} {elapsed:.2f}s", flush=True)
                            del input_ids, output
                        except Exception as exc:
                            record_failure(out / "failures.jsonl", key=key, exc=exc)
                            atomic_write_json(out / "status.json", dict(complete=False, status="failed", key=key))
                            raise
                        finally:
                            capture_hook.remove()
                            model.clear_eviction_experiment_state()
                        new_records += 1
                        if args.max_new_records and new_records >= args.max_new_records:
                            result = summarize(rows, samples, contexts, methods)
                            atomic_write_json(out / "summary.json", result)
                            atomic_write_json(out / "status.json", dict(complete=result["complete"], status="record_limit"))
                            return 0
    result = summarize(rows, samples, contexts, methods)
    atomic_write_json(out / "summary.json", result)
    atomic_write_json(out / "status.json", dict(complete=result["complete"],
                                               status="complete" if result["complete"] else "sample_limit"))
    tracker.update(len(rows), finished=result["complete"])
    return 0


def analyze(args):
    frozen = json.loads(Path(args.samples_json).read_text(encoding="utf-8"))
    rows, methods, reference = [], [], None
    for directory in args.run_dirs:
        path = Path(directory)
        identity = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        comparable = {k: v for k, v in identity.items() if k != "methods"}
        if identity["samples_sha"] != frozen["samples_sha"] or (reference is not None and comparable != reference):
            raise ValueError("run directories have different samples, source or protocol")
        reference = comparable
        methods.extend(identity["methods"])
        rows.extend(JsonlStore(path / "predictions.jsonl", key_fields=("task", "sample_id", "context", "method")).records())
    if len(set(methods)) != len(methods):
        raise ValueError("duplicate method groups; do not mix pilot and formal outputs")
    result = summarize(rows, frozen["samples"], frozen["identity"]["contexts"], methods)
    out = Path(args.output_dir)
    atomic_write_json(out / "summary.json", result)
    atomic_write_json(out / "paired_deltas.json", result["paired_deltas"])
    with (out / "scores.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("context", "method", "task", "score", "samples"))
        writer.writeheader()
        writer.writerows(result["table"])
    times = [r["runtime_seconds"] for r in rows]
    atomic_write_json(out / "timing.json", dict(records=len(rows), total_seconds=sum(times),
                                               mean_seconds=float(np.mean(times)) if times else None))
    print(json.dumps(dict(complete=result["complete"], observed_records=len(rows)), indent=2))
    return 0 if result["complete"] else 2


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare", help="CPU tokenizer + dataset selection, no weights")
    p.add_argument("--model-path", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    p.add_argument("--contexts", nargs="+", type=int, default=[8192])
    p.add_argument("--samples-per-task", type=int, default=24)
    p.add_argument("--min-input-tokens", type=int, default=0)
    p.add_argument("--source-samples", nargs="*", default=[])
    p.add_argument("--longbench-archive", default=None,
                   help="explicit official LongBench data.zip path; bypasses all Hub requests")
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--hf-endpoint", default=None)
    p.set_defaults(func=prepare)
    p = sub.add_parser("run")
    p.add_argument("--model-path", required=True)
    p.add_argument("--samples-json", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--methods", nargs="+", choices=METHODS, default=list(ABLATIONS))
    p.add_argument("--retained-ratio", type=float, default=.60)
    p.add_argument("--score-queries", type=int, default=512)
    p.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    p.add_argument("--device", default="cuda")
    add_model_parallel_arguments(p)
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--hf-endpoint", default=None)
    p.add_argument("--max-new-records", type=int, default=0, help="0 = unlimited; resume the same command to continue")
    p.add_argument("--max-samples-per-task", type=int, default=0, help="balanced pilot limit; 0 = all frozen samples")
    p.set_defaults(func=run)
    p = sub.add_parser("analyze", help="CPU-only merge of disjoint, identical-protocol runs")
    p.add_argument("--samples-json", required=True)
    p.add_argument("--run-dirs", nargs="+", required=True)
    p.add_argument("--output-dir", required=True)
    p.set_defaults(func=analyze)
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    raise SystemExit(args.func(args))
