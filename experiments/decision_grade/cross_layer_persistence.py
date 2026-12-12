"""Large-sample cross-layer importance persistence experiment."""

from __future__ import annotations

import argparse
import csv
import itertools
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata

from .common import JsonlStore, RuntimeTracker, add_common_arguments, atomic_write_json, collect_environment, failure_counts, load_local_model, record_failure, seed_everything, set_hf_endpoint, write_or_validate_manifest
from .datasets import load_persistence_windows
from .statistics import describe
from .protocols import protocol_metadata, resolve_protocol


DEFAULT_LAYERS = (0, 1, 2, 4, 6, 8, 10, 12, 16, 20)
CONTROL_METRICS = (
    "raw_spearman",
    "eligibility_normalized_spearman",
    "raw_position_binned_spearman",
    "eligibility_normalized_position_binned_spearman",
    "raw_jaccard",
    "eligibility_normalized_jaccard",
    "uniform_raw_spearman_a",
    "uniform_raw_spearman_b",
    "uniform_normalized_spearman_a",
    "uniform_normalized_spearman_b",
)


def eligibility_counts(sample_positions, n_tokens: int) -> np.ndarray:
    """Count sampled causal query rows that can attend to each token."""
    positions = np.asarray(sample_positions, dtype=np.int64)
    if n_tokens < 0:
        raise ValueError("n_tokens must be non-negative")
    if positions.ndim != 1:
        raise ValueError("sample_positions must be one-dimensional")
    if positions.size and (positions.min() < 0 or positions.max() >= n_tokens):
        raise ValueError("sample_positions are outside the token region")
    token_positions = np.arange(n_tokens, dtype=np.int64)
    return (positions[:, None] >= token_positions[None, :]).sum(axis=0)


def uniform_causal_expected_mass(sample_positions, n_tokens: int) -> np.ndarray:
    """Expected column mass when each sampled causal row is uniform."""
    positions = np.asarray(sample_positions, dtype=np.int64)
    eligibility_counts(positions, n_tokens)
    expected = np.zeros(n_tokens, dtype=np.float64)
    for query_position in positions:
        expected[: query_position + 1] += 1.0 / float(query_position + 1)
    return expected


def normalize_visibility_scores(
    attention_mass, value_norm, eligibility,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return raw and eligibility-normalized value-aware scores.

    Both vectors use the identical candidate set with at least one eligible
    sampled query. This prevents a zero-eligibility tail from changing top-k.
    """
    attention = np.asarray(attention_mass, dtype=np.float64)
    values = np.asarray(value_norm, dtype=np.float64)
    counts = np.asarray(eligibility, dtype=np.int64)
    if attention.ndim != 1 or attention.shape != values.shape or attention.shape != counts.shape:
        raise ValueError("attention_mass, value_norm, and eligibility must be paired vectors")
    eligible = counts > 0
    raw = attention[eligible] * values[eligible]
    normalized = attention[eligible] / counts[eligible] * values[eligible]
    return raw, normalized, eligible


def binned_spearman(a, b, bins: int = 8) -> float:
    """Average within-position-bin Spearman correlations by token count."""
    a = np.asarray(a)
    b = np.asarray(b)
    if a.ndim != 1 or a.shape != b.shape or a.size < 2:
        raise ValueError("paired vectors must have the same length >= 2")
    if bins < 1:
        raise ValueError("bins must be positive")
    correlations = []
    weights = []
    for indices in np.array_split(np.arange(a.size), min(bins, a.size)):
        if indices.size < 2:
            continue
        correlations.append(spearman(a[indices], b[indices]))
        weights.append(indices.size)
    if not correlations:
        return 0.0
    return float(np.average(correlations, weights=weights))


def _flat_numpy(value, *, dtype=np.float64) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    array = np.asarray(value, dtype=dtype)
    if array.ndim == 2 and array.shape[0] == 1:
        array = array[0]
    if array.ndim != 1:
        raise ValueError("observer values must be one-dimensional per sample")
    return array


def build_pair_record(
    layer_a: dict,
    layer_b: dict,
    *,
    topk_ratio: float,
    position_bins: int,
) -> dict:
    """Compute paired causal-control metrics from two observer records."""
    positions_a = _flat_numpy(layer_a["sample_positions"], dtype=np.int64)
    positions_b = _flat_numpy(layer_b["sample_positions"], dtype=np.int64)
    if not np.array_equal(positions_a, positions_b):
        raise ValueError("layers must use identical sampled query positions")
    eligibility_a = _flat_numpy(layer_a["eligibility"], dtype=np.int64)
    eligibility_b = _flat_numpy(layer_b["eligibility"], dtype=np.int64)
    if not np.array_equal(eligibility_a, eligibility_b):
        raise ValueError("layers must use identical causal eligibility")

    raw_a, normalized_a, eligible_a = normalize_visibility_scores(
        _flat_numpy(layer_a["attention_mass"]),
        _flat_numpy(layer_a["value_norm"]),
        eligibility_a,
    )
    raw_b, normalized_b, eligible_b = normalize_visibility_scores(
        _flat_numpy(layer_b["attention_mass"]),
        _flat_numpy(layer_b["value_norm"]),
        eligibility_b,
    )
    if not np.array_equal(eligible_a, eligible_b):
        raise ValueError("layers do not share an eligible candidate set")

    raw_jaccard, raw_intersection, raw_union = topk_jaccard(
        raw_a, raw_b, topk_ratio
    )
    normalized_jaccard, normalized_intersection, normalized_union = topk_jaccard(
        normalized_a, normalized_b, topk_ratio
    )
    uniform_raw = uniform_causal_expected_mass(
        positions_a, eligibility_a.size
    )[eligible_a]
    uniform_normalized = uniform_raw / eligibility_a[eligible_a]
    return {
        "raw_spearman": spearman(raw_a, raw_b),
        "eligibility_normalized_spearman": spearman(normalized_a, normalized_b),
        "raw_position_binned_spearman": binned_spearman(
            raw_a, raw_b, bins=position_bins
        ),
        "eligibility_normalized_position_binned_spearman": binned_spearman(
            normalized_a, normalized_b, bins=position_bins
        ),
        "raw_jaccard": raw_jaccard,
        "raw_overlap_count": raw_intersection,
        "raw_union_count": raw_union,
        "eligibility_normalized_jaccard": normalized_jaccard,
        "eligibility_normalized_overlap_count": normalized_intersection,
        "eligibility_normalized_union_count": normalized_union,
        "uniform_raw_spearman_a": spearman(raw_a, uniform_raw),
        "uniform_raw_spearman_b": spearman(raw_b, uniform_raw),
        "uniform_normalized_spearman_a": spearman(
            normalized_a, uniform_normalized
        ),
        "uniform_normalized_spearman_b": spearman(
            normalized_b, uniform_normalized
        ),
        "eligible_tokens": int(eligible_a.sum()),
        "zero_eligibility_tokens": int((~eligible_a).sum()),
        "sampled_queries": int(positions_a.size),
    }


def spearman(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    if a.size != b.size or a.size < 2:
        raise ValueError("paired vectors must have the same length >= 2")
    ra, rb = rankdata(a), rankdata(b)
    if np.std(ra) == 0 or np.std(rb) == 0:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def topk_jaccard(a, b, ratio=0.30):
    k = max(1, int(np.ceil(len(a) * ratio)))
    sa = set(np.argpartition(np.asarray(a), -k)[-k:].tolist())
    sb = set(np.argpartition(np.asarray(b), -k)[-k:].tolist())
    inter, union = len(sa & sb), len(sa | sb)
    return inter / union, inter, union


def summarize_records(records, seed=2027):
    groups = {}
    for record in records:
        key = (record["domain"], record["layer_a"], record["layer_b"])
        groups.setdefault(key, []).append(record)
    output = []
    for group_index, (key, rows) in enumerate(sorted(groups.items())):
        base = {"domain": key[0], "layer_a": key[1], "layer_b": key[2]}
        available = [metric for metric in CONTROL_METRICS if metric in rows[0]]
        if not available:
            available = [metric for metric in ("spearman", "jaccard") if metric in rows[0]]
        for metric in available:
            output.append({**base, "metric": metric,
                           **describe((r[metric] for r in rows), seed=seed + group_index)})
    return output


def validate_cross_layer_grid(records, samples, layers):
    expected = {(sample["sample_id"], a, b) for sample in samples
                for a, b in itertools.combinations(layers, 2)}
    observed = [(row["sample_id"], row["layer_a"], row["layer_b"]) for row in records]
    if len(observed) != len(set(observed)):
        raise RuntimeError("duplicate cross-layer result keys")
    missing = expected - set(observed)
    extra = set(observed) - expected
    if missing or extra:
        raise RuntimeError(f"incomplete cross-layer grid: missing={len(missing)}, extra={len(extra)}")
    return len(expected)


def cross_sample_complete(records, sample_id, layers):
    expected={(sample_id,a,b) for a,b in itertools.combinations(layers,2)}
    observed={(row["sample_id"],row["layer_a"],row["layer_b"]) for row in records
              if row["sample_id"]==sample_id}
    return observed==expected


def write_report_files(out, summary, layers, label="Cross-layer persistence"):
    metrics = sorted({row["metric"] for row in summary})
    matrix_metrics = [metric for metric in metrics if metric in {
        "spearman", "jaccard", "raw_spearman", "raw_jaccard",
        "eligibility_normalized_spearman", "eligibility_normalized_jaccard",
    }]
    for metric in matrix_metrics:
        rows=[]
        for domain in ("natural","code"):
            for a in layers:
                row={"domain":domain,"layer":a}
                for b in layers:
                    if a==b: row[str(b)]=1.0
                    else:
                        lo,hi=sorted((a,b)); match=next((x for x in summary if x["domain"]==domain and x["layer_a"]==lo and x["layer_b"]==hi and x["metric"]==metric),None)
                        row[str(b)]="" if match is None else match["mean"]
                rows.append(row)
        with (out/f"{metric}_mean.csv").open("w",newline="",encoding="utf-8") as f:
            fields=["domain","layer",*[str(x) for x in layers]];w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    lines=["\\begin{tabular}{llrrr}",
           f"\\multicolumn{{5}}{{c}}{{{label}}} \\\\",
           "Domain & Layers & Metric & Mean & 95\\% CI \\\\","\\hline"]
    for r in summary:
        lines.append(f"{r['domain']} & {r['layer_a']}--{r['layer_b']} & {r['metric']} & {r['mean']:.3f} & [{r['ci95_low']:.3f}, {r['ci95_high']:.3f}] \\\\")
    lines.append("\\end{tabular}");(out/"summary.tex").write_text("\n".join(lines)+"\n",encoding="utf-8")
    if summary:
        with (out / "table_cross_layer_control.csv").open(
            "w", newline="", encoding="utf-8"
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=summary[0].keys())
            writer.writeheader()
            writer.writerows(summary)
        atomic_write_json(out / "paper_numbers.json", {
            "cross_layer_control": summary,
        })
        _write_control_plot(out / "fig_cross_layer_control.pdf", summary, layers)


def _write_control_plot(path: Path, summary: list[dict], layers) -> None:
    """Write compact raw-versus-controlled cross-layer heatmaps."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    selected = (
        "raw_spearman",
        "eligibility_normalized_spearman",
        "raw_jaccard",
        "eligibility_normalized_jaccard",
    )
    index = {layer: offset for offset, layer in enumerate(layers)}
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 7.8), constrained_layout=True)
    for axis, metric in zip(axes.flat, selected):
        matrix = np.eye(len(layers), dtype=np.float64)
        for a, b in itertools.combinations(layers, 2):
            values = [
                float(row["mean"])
                for row in summary
                if row["metric"] == metric
                and row["layer_a"] == a and row["layer_b"] == b
            ]
            value = float(np.mean(values)) if values else np.nan
            matrix[index[a], index[b]] = value
            matrix[index[b], index[a]] = value
        image = axis.imshow(matrix, vmin=0.0, vmax=1.0, cmap="viridis")
        axis.set_title(metric.replace("_", " "))
        axis.set_xticks(range(len(layers)), labels=layers, rotation=45)
        axis.set_yticks(range(len(layers)), labels=layers)
        axis.set_xlabel("Layer")
        axis.set_ylabel("Layer")
    fig.colorbar(image, ax=axes, shrink=0.78, label="Pairwise persistence")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def run(args):
    session_started = time.perf_counter()
    run_started_at = datetime.now(timezone.utc).isoformat()
    set_hf_endpoint(args.hf_endpoint); seed_everything(args.seed)
    protocol = resolve_protocol("cross_layer", smoke=args.smoke_test,
                                calibration=args.calibration, full_scale=args.full_scale)
    for name, supplied, resolved in (
        ("count_per_domain", args.count_per_domain, protocol.count_per_domain),
        ("window_size", args.window_size, protocol.window_size),
        ("min_tokens", args.min_tokens, protocol.min_tokens),
        ("score_queries", args.score_queries, protocol.score_queries),
        ("layers", tuple(args.layers) if args.layers else None, protocol.layers),
    ):
        if supplied is not None and supplied != resolved:
            raise ValueError(f"--{name.replace('_','-')} conflicts with preset {protocol.preset}")
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    model, tokenizer = load_local_model(args.model_path, dtype=args.dtype, device=args.device)
    count = protocol.count_per_domain; window = protocol.window_size; layers = list(protocol.layers)
    samples_path = out / "samples.json"
    if samples_path.exists() and args.resume:
        import json; samples = json.loads(samples_path.read_text(encoding="utf-8"))
    else:
        samples = load_persistence_windows(tokenizer, count_per_domain=count, seed=args.seed,
                                           window_size=window, min_tokens=protocol.min_tokens,
                                           candidate_window_limit=protocol.candidate_window_limit)
        atomic_write_json(samples_path, samples)
    if len(samples) != 2 * protocol.count_per_domain:
        raise RuntimeError(f"persistence sampling produced {len(samples)} samples; expected {2 * protocol.count_per_domain}")
    sampling_scope = samples[0].get("sampling_scope", "unknown") if samples else "unknown"
    selection = ("reservoir_over_full_corpus" if sampling_scope == "full_corpus_scan"
                 else sampling_scope)
    resolved = protocol_metadata(protocol, seed=args.seed,
                                 sample_selection=selection)
    resolved["topk_ratio"] = float(args.topk_ratio)
    resolved.update({
        "score_definition": "rope_complete_mla_value_aware",
        "query_sampling": "prompt_wide_stratified",
        "causal_control": "eligibility_normalized_plus_position_bins_and_uniform_null",
        "position_bins": int(args.position_bins),
    })
    write_or_validate_manifest(out / "manifest.json", {**collect_environment(args.model_path), "parameters": vars(args), "protocol": resolved}, resume=args.resume)
    store = JsonlStore(out / "raw.jsonl", key_fields=("sample_id", "layer_a", "layer_b"), resume=args.resume)
    existing = len(store.records()); completed = existing
    tracker = RuntimeTracker(out / "runtime.json", preset=protocol.preset,
                             expected=protocol.expected_records, initial_completed=existing,
                             session_started_monotonic=session_started,
                             run_started_at=run_started_at)
    for sample_index, sample in enumerate(samples):
        if cross_sample_complete(store.records(),sample["sample_id"],layers):
            continue
        observed = {}
        def callback(record): observed[record["layer_idx"]] = record
        model.configure_eviction_experiment(method="full_cache", enabled=False,
                                            target_cache_size=None, score_queries=protocol.score_queries)
        model.configure_importance_observer(
            layers,
            callback,
            seed=args.seed + sample_index,
            rope_complete=True,
            query_sampling="stratified",
        )
        ids = torch.tensor([sample["token_ids"]], device=args.device)
        try:
            with torch.inference_mode(): model(input_ids=ids, use_cache=True)
        except Exception as exc:
            record_failure(out / "failures.jsonl", key={"sample_id": sample["sample_id"]}, exc=exc)
            model.clear_eviction_experiment_state(); torch.cuda.empty_cache()
            raise
        missing=set(layers)-set(observed)
        if missing:
            raise RuntimeError(f"observer produced no scores for layers {sorted(missing)}")
        for a, b in itertools.combinations(layers, 2):
            if a not in observed or b not in observed: continue
            metrics = build_pair_record(
                observed[a], observed[b], topk_ratio=args.topk_ratio,
                position_bins=args.position_bins,
            )
            appended = store.append({
                "sample_id": sample["sample_id"], "domain": sample["domain"],
                "layer_a": a, "layer_b": b, **metrics,
                # Legacy aliases keep older summarizers readable without
                # changing the controlled metrics used by this experiment.
                "spearman": metrics["raw_spearman"],
                "jaccard": metrics["raw_jaccard"],
                "overlap_count": metrics["raw_overlap_count"],
                "union_count": metrics["raw_union_count"],
            })
            completed += int(appended)
        runtime = tracker.update(completed)
        remaining = runtime["projected_remaining_seconds"]
        remaining_text = "unknown" if remaining is None else f"{remaining/3600:.2f}h"
        print(f"Cross-layer {sample_index+1}/{len(samples)} samples; records={completed}/{protocol.expected_records}; remaining={remaining_text}", flush=True)
        model.clear_eviction_experiment_state()
    records = store.records(); expected = validate_cross_layer_grid(records, samples, layers)
    summary = summarize_records(records, args.seed)
    failures = failure_counts(
        out / "failures.jsonl", key_fields=("sample_id",),
        successful_keys={(sample["sample_id"],) for sample in samples},
    )
    summary_protocol = {**resolved, "observed_valid_records": len(records), **failures}
    atomic_write_json(out / "summary.json", {"protocol": summary_protocol, "rows": summary})
    tracker.update(len(records), finished=True)
    if summary:
        with (out / "summary.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=summary[0].keys()); w.writeheader(); w.writerows(summary)
    label = (f"Cross-layer persistence: {len(samples)} {protocol.window_size}-token "
             f"windows ({protocol.count_per_domain} per domain)")
    write_report_files(out,summary,layers,label)


def build_parser():
    p = argparse.ArgumentParser(description=__doc__); add_common_arguments(p)
    p.add_argument("--count-per-domain", type=int, default=None); p.add_argument("--window-size", type=int, default=None)
    p.add_argument("--min-tokens", type=int, default=None); p.add_argument("--score-queries", type=int, default=None)
    p.add_argument("--topk-ratio", type=float, default=.30); p.add_argument("--layers", type=int, nargs="+", default=None)
    p.add_argument("--position-bins", type=int, default=8)
    return p


if __name__ == "__main__": run(build_parser().parse_args())
