"""Re-run the main-paper tables with the finalized Effective-Support router.

This is the single entry point for:
  * Table 2: adaptive c70/c60 system measurements with length-aware
    50--70% physical-retention windows;
  * Table 3: exploratory suffix PPL and multi-needle NIAH, including the
    matched single-layer/committee ablation;
  * Table 4: fixed-70% suffix PPL plus the fixed-50% FP16 CarveKV eviction
    latency/peak-memory microbenchmark.

The already completed four-task confirmatory LongBench run (Figure 3) is
deliberately not repeated here.
"""

from __future__ import annotations

import argparse
import csv
import gc
import inspect
import json
import math
import os
import time
import warnings
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable

# Set the allocator policy before the first CUDA runtime call.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from transformers.cache_utils import DynamicCache

from experiments.decision_grade.common import (
    JsonlStore,
    atomic_write_json,
    collect_environment,
    load_local_model,
    seed_everything,
    set_hf_endpoint,
)
from experiments.decision_grade.datasets import deterministic_suffix_windows
from experiments.decision_grade.model_adapter import (
    cache_lengths,
    configure_method,
    solve_original_keep_count,
    target_cache_entries,
)
from experiments.decision_grade.suffix_ppl_matched_budget import (
    build_suffix_forward_inputs,
    suffix_nll,
    validate_complete_grid,
)


PAPER_PROTOCOL = {
    "table2": {
        "contexts": [4096, 8192, 16384, 32768, 65536],
        "variants": ["baseline", "c70", "c60"],
        "physical_retention_schedule": {
            "base_context": 4096,
            "global_min": 0.50,
            "global_max": 0.70,
            "window_width": 0.04,
            "decay_per_doubling": 0.03,
            "upper_at_base": {
                "c60": 0.65,
                "c70": 0.70,
            },
        },
        "measurements_per_cell": 1,
    },
    "table3": {
        "variants": [
            "baseline",
            "c85",
            "c90",
            "hd_c90",
            "fixed_ratio_70",
            "single_L6",
            "single_L12",
        ],
        "suffix": {
            "windows": 20,
            "prefix_length": 4096,
            "suffix_length": 512,
            "stride": 512,
            "aggregation": "mean_window_ppl",
        },
        "niah": {
            "protocol_version": "calibrated_paired_v1",
            "contexts": [4096, 8192],
            "depths": [0.10, 0.30, 0.50, 0.70, 0.90],
            "needles": [
                73847,
                51293,
                88421,
                62017,
                39584,
                14729,
                96351,
                42683,
                57109,
                80933,
                25461,
                69713,
                34187,
                77539,
                91847,
                48329,
                15673,
                86741,
                23059,
                64927,
            ],
            "distractors": 6,
            "hard_filler": False,
            "confusable_decoys": True,
            "baseline_min_recall": 0.90,
        },
    },
    "table4": {
        "suffix": {
            "variants": [
                "baseline",
                "carvekv",
                "streamingllm",
                "snapkv_mla_adapted",
            ],
            "windows": 50,
            "prefix_length": 4096,
            "suffix_length": 512,
            "stride": 512,
            "retained_ratio": 0.70,
            "aggregation": "mean_window_ppl",
        },
        "microbenchmark": {
            "contexts": [2048, 4096, 8192],
            "retained_ratio": 0.50,
            "warmups": 3,
            "repeats": 10,
            "dtype": "fp16",
        },
    },
}

NIAH_KEY_FIELDS = (
    "protocol_version",
    "variant",
    "context",
    "depth",
    "needle",
)

SCORE_LAYERS = [4, 6, 8, 12, 16]
DECISION_LAYER = 16
SCORE_QUERIES = 512
POOL_RATIO = 4
SINK_TOKENS = 4
RECENT_TOKENS = 16

_VARIANTS = {
    "c70": dict(floor=0.70, pool=4, layers=SCORE_LAYERS, min_keep=0.30, max_keep=0.98),
    "c60": dict(floor=0.60, pool=4, layers=SCORE_LAYERS, min_keep=0.30, max_keep=0.98),
    "c90": dict(floor=0.90, pool=4, layers=SCORE_LAYERS, min_keep=0.30, max_keep=0.98),
    "c85": dict(floor=0.85, pool=4, layers=SCORE_LAYERS, min_keep=0.30, max_keep=0.98),
    "hd_c90": dict(floor=0.90, pool=0, layers=SCORE_LAYERS, min_keep=0.30, max_keep=0.98),
    "fixed_ratio_70": dict(
        floor=0.90, pool=4, layers=SCORE_LAYERS, min_keep=0.70, max_keep=0.70
    ),
    # The decision layer, router, budget, and soft eviction stay matched to c90.
    # Only the source of the global score changes, which isolates committee use.
    "single_L6": dict(floor=0.90, pool=4, layers=[6], min_keep=0.30, max_keep=0.98),
    "single_L12": dict(floor=0.90, pool=4, layers=[12], min_keep=0.30, max_keep=0.98),
    "carvekv_fixed": dict(
        floor=0.90, pool=4, layers=SCORE_LAYERS, min_keep=0.30, max_keep=0.98
    ),
}


class _LazyCausalMask:
    """Materialize only the query rows requested by chunked latent attention."""

    def __init__(
        self,
        *,
        batch_size: int,
        query_length: int,
        key_length: int,
        past_key_values_length: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        self._shape = (int(batch_size), 1, int(query_length), int(key_length))
        self.past_key_values_length = int(past_key_values_length)
        self.device = device
        self.dtype = dtype

    @property
    def shape(self) -> tuple[int, int, int, int]:
        return self._shape

    @property
    def ndim(self) -> int:
        return 4

    def to(self, device, non_blocking=False):
        # Accelerate moves block kwargs between devices. Copy only this small
        # descriptor; materialize causal rows on the receiving layer's device.
        return type(self)(batch_size=self._shape[0], query_length=self._shape[2],
                          key_length=self._shape[3],
                          past_key_values_length=self.past_key_values_length,
                          device=torch.device(device), dtype=self.dtype)

    def size(self, dim: int | None = None):
        if dim is None:
            return self._shape
        return self._shape[dim]

    @staticmethod
    def _slice_bounds(selector: Any, length: int) -> tuple[int, int, int]:
        if isinstance(selector, slice):
            return selector.indices(length)
        if isinstance(selector, int):
            index = selector + length if selector < 0 else selector
            if not 0 <= index < length:
                raise IndexError(index)
            return index, index + 1, 1
        raise TypeError("lazy causal mask supports integer and slice indexing only")

    def __getitem__(self, index: Any) -> torch.Tensor:
        if not isinstance(index, tuple) or not 3 <= len(index) <= 4:
            raise TypeError("lazy causal mask expects [batch, head, query, optional-key]")
        batch_start, batch_stop, batch_step = self._slice_bounds(
            index[0], self._shape[0]
        )
        head_start, head_stop, head_step = self._slice_bounds(index[1], 1)
        query_start, query_stop, query_step = self._slice_bounds(
            index[2], self._shape[2]
        )
        key_selector = index[3] if len(index) == 4 else slice(None)
        key_start, key_stop, key_step = self._slice_bounds(
            key_selector, self._shape[3]
        )
        if any(step != 1 for step in (batch_step, head_step, query_step, key_step)):
            raise ValueError("lazy causal mask does not support strided slices")

        query_positions = torch.arange(
            query_start,
            query_stop,
            device=self.device,
            dtype=torch.long,
        ).unsqueeze(1)
        query_positions = query_positions + self.past_key_values_length
        key_positions = torch.arange(
            key_start,
            key_stop,
            device=self.device,
            dtype=torch.long,
        ).unsqueeze(0)
        blocked = key_positions > query_positions
        rows = query_stop - query_start
        columns = key_stop - key_start
        mask = torch.zeros((rows, columns), device=self.device, dtype=self.dtype)
        mask.masked_fill_(blocked, torch.finfo(self.dtype).min)
        return mask.view(1, 1, rows, columns).expand(
            batch_stop - batch_start,
            head_stop - head_start,
            rows,
            columns,
        )


@contextmanager
def _lazy_prefill_causal_mask(model: Any):
    """Temporarily bypass the dense Transformers 4D mask for chunked prefill."""
    forward = getattr(model.model, "_old_forward", model.model.forward)
    forward = getattr(forward, "__func__", forward)
    namespace = forward.__globals__
    name = "_prepare_4d_causal_attention_mask"
    original = namespace.get(name)
    if original is None:
        raise RuntimeError("model forward does not expose the causal-mask helper")

    def prepare(attention_mask, input_shape, inputs_embeds, past_length, *extra, **kwargs):
        if extra or kwargs:
            return original(
                attention_mask,
                input_shape,
                inputs_embeds,
                past_length,
                *extra,
                **kwargs,
            )
        if attention_mask is not None:
            if attention_mask.ndim != 2 or not bool(torch.all(attention_mask != 0)):
                return original(attention_mask, input_shape, inputs_embeds, past_length)
        batch_size, query_length = (int(input_shape[0]), int(input_shape[1]))
        return _LazyCausalMask(
            batch_size=batch_size,
            query_length=query_length,
            key_length=query_length + int(past_length),
            past_key_values_length=int(past_length),
            device=inputs_embeds.device,
            dtype=inputs_embeds.dtype,
        )

    namespace[name] = prepare
    try:
        yield
    finally:
        namespace[name] = original


def configure_paper_variant(
    model: Any,
    variant: str,
    *,
    target_cache_size: int | None = None,
    score_queries: int = SCORE_QUERIES,
) -> dict[str, Any]:
    """Configure a paper-table condition using the finalized routed selector."""
    if variant == "baseline":
        model.configure_eviction_experiment(
            enabled=False,
            method="full_cache",
            target_cache_size=None,
            score_queries=int(score_queries),
        )
        return {
            "paper_variant": variant,
            "method": "full_cache",
            "adaptive_budget": False,
            "physical_target_entries": None,
        }
    if variant not in _VARIANTS:
        raise ValueError(f"unknown paper variant: {variant}")
    if variant != "carvekv_fixed" and target_cache_size is not None:
        raise ValueError(f"{variant} is adaptive and must not receive a fixed target")
    if variant == "carvekv_fixed" and target_cache_size is None:
        raise ValueError("carvekv_fixed requires target_cache_size")

    spec = _VARIANTS[variant]
    model.configure_eviction_experiment(
        enabled=True,
        method="effective_support_routed",
        target_cache_size=target_cache_size,
        score_queries=int(score_queries),
    )
    for layer in model.model.layers:
        attn = layer.self_attn
        attn.latent_eviction_coverage_floor = float(spec["floor"])
        attn.latent_eviction_min_keep = float(spec["min_keep"])
        attn.latent_eviction_max_keep = float(spec["max_keep"])
        attn.latent_eviction_pool_ratio = int(spec["pool"])
        attn.latent_eviction_score_layers = list(spec["layers"])
        attn.latent_eviction_decision_layer = DECISION_LAYER
        attn.latent_eviction_effective_support_router = True
        attn.latent_eviction_rope_complete_score = True
        attn.latent_eviction_query_sampling = "stratified"
        attn.latent_eviction_committee_aggregation = "rank_coverage"

    return {
        "paper_variant": variant,
        "method": "effective_support_routed",
        "adaptive_budget": target_cache_size is None,
        "physical_target_entries": target_cache_size,
        "coverage_floor": float(spec["floor"]),
        "pool_ratio": int(spec["pool"]),
        "score_layers": list(spec["layers"]),
        "decision_layer": DECISION_LAYER,
        "min_keep": float(spec["min_keep"]),
        "max_keep": float(spec["max_keep"]),
        "score_queries": int(score_queries),
        "router": "effective_support_quota",
        "committee_aggregation": "rank_coverage",
        "query_sampling": "prompt_wide_stratified",
        "rope_complete": True,
    }


def _table2_physical_retention_window(
    context: int,
    variant: str,
) -> tuple[float, float]:
    """Resolve the Table 2 physical-retention window for one context."""
    protocol = PAPER_PROTOCOL["table2"]
    schedule = protocol["physical_retention_schedule"]
    contexts = protocol["contexts"]
    if variant not in schedule["upper_at_base"]:
        raise ValueError(f"unsupported Table 2 variant: {variant}")
    if context not in contexts:
        raise ValueError(f"unsupported Table 2 context: {context}")

    context_doublings = contexts.index(context)
    upper = (
        float(schedule["upper_at_base"][variant])
        - context_doublings * float(schedule["decay_per_doubling"])
    )
    global_min = float(schedule["global_min"])
    global_max = float(schedule["global_max"])
    upper = min(global_max, max(global_min, upper))
    lower = max(global_min, upper - float(schedule["window_width"]))
    if not global_min <= lower < upper <= global_max:
        raise ValueError("length-aware Table 2 retention window is invalid")
    return round(lower, 10), round(upper, 10)


def _adaptive_physical_bounds(
    seq_len: int,
    *,
    min_physical_ratio: float,
    max_physical_ratio: float,
    protected: int = SINK_TOKENS + RECENT_TOKENS,
    pool_ratio: int = POOL_RATIO,
) -> dict[str, int | float]:
    """Map physical cache bounds to exact adaptive mid-token ratio clamps."""
    if not 0.0 < min_physical_ratio < max_physical_ratio <= 1.0:
        raise ValueError("physical retention bounds must satisfy 0 < min < max <= 1")
    protected = min(int(seq_len), max(0, int(protected)))
    n_mid = int(seq_len) - protected
    if n_mid <= 0:
        raise ValueError("sequence must contain at least one unprotected token")

    min_physical = target_cache_entries(seq_len, min_physical_ratio, protected)
    max_physical = target_cache_entries(seq_len, max_physical_ratio, protected)
    min_original = solve_original_keep_count(
        seq_len, min_physical, protected, pool_ratio
    )
    max_original = solve_original_keep_count(
        seq_len, max_physical, protected, pool_ratio
    )
    min_mid = min_original - protected
    max_mid = max_original - protected
    if not 0 <= min_mid < max_mid <= n_mid:
        raise ValueError("physical bounds do not yield valid adaptive mid-token bounds")

    # _adaptive_budget converts ratios with int(n_mid * ratio). Choosing the
    # midpoint of each integer bin makes that conversion reproduce the exact
    # original-token counts solved above.
    return {
        "min_physical_entries": int(min_physical),
        "max_physical_entries": int(max_physical),
        "min_mid_keep": int(min_mid),
        "max_mid_keep": int(max_mid),
        "min_mid_keep_ratio": (min_mid + 0.5) / n_mid,
        "max_mid_keep_ratio": (max_mid + 0.5) / n_mid,
    }


def configure_table2_variant(
    model: Any,
    variant: str,
    *,
    context: int,
    score_queries: int = SCORE_QUERIES,
) -> dict[str, Any]:
    """Configure an adaptive Table 2 condition with physical cache bounds."""
    metadata = configure_paper_variant(
        model, variant, target_cache_size=None, score_queries=score_queries
    )
    if variant == "baseline":
        return metadata
    if variant not in {"c60", "c70"}:
        raise ValueError(f"unsupported Table 2 variant: {variant}")

    lower, upper = _table2_physical_retention_window(context, variant)
    bounds = _adaptive_physical_bounds(
        context,
        min_physical_ratio=float(lower),
        max_physical_ratio=float(upper),
        protected=SINK_TOKENS + RECENT_TOKENS,
        pool_ratio=POOL_RATIO,
    )
    for layer in model.model.layers:
        attn = layer.self_attn
        attn.latent_eviction_min_keep = float(bounds["min_mid_keep_ratio"])
        attn.latent_eviction_max_keep = float(bounds["max_mid_keep_ratio"])
    metadata.update(bounds)
    metadata["min_keep"] = float(bounds["min_mid_keep_ratio"])
    metadata["max_keep"] = float(bounds["max_mid_keep_ratio"])
    metadata["physical_retention_bounds"] = [float(lower), float(upper)]
    metadata["physical_retention_schedule"] = "length_aware_log2_decay"
    return metadata


def mean_window_perplexity(rows: Iterable[dict[str, Any]]) -> float:
    ppls = [math.exp(float(row["nll_sum"]) / int(row["scored_tokens"])) for row in rows]
    if not ppls:
        raise ValueError("mean window PPL requires at least one row")
    return sum(ppls) / len(ppls)


def configure_table4_variant(
    model: Any,
    variant: str,
    *,
    target_cache_size: int | None,
    score_queries: int = SCORE_QUERIES,
) -> dict[str, Any]:
    """Configure one fixed-budget Table 4 condition."""
    if variant == "baseline":
        if target_cache_size is not None:
            raise ValueError("baseline must not receive a fixed cache target")
        return configure_paper_variant(model, "baseline", score_queries=score_queries)
    if target_cache_size is None:
        raise ValueError(f"{variant} requires target_cache_size")
    if variant == "carvekv":
        metadata = configure_paper_variant(
            model,
            "carvekv_fixed",
            target_cache_size=target_cache_size,
            score_queries=score_queries,
        )
    elif variant in {"streamingllm", "snapkv_mla_adapted"}:
        metadata = configure_method(
            model,
            variant,
            target_entries=target_cache_size,
            score_queries=score_queries,
        )
    else:
        raise ValueError(f"unknown Table 4 variant: {variant}")
    return {
        **metadata,
        "paper_variant": variant,
        "physical_target_entries": target_cache_size,
    }


_TABLE4_DISPLAY_NAMES = {
    "baseline": "Full cache",
    "carvekv": "CarveKV",
    "streamingllm": "StreamingLLM",
    "snapkv_mla_adapted": "SnapKV-style MLA adapted",
}


def summarize_table4_ppl(
    rows: list[dict[str, Any]],
    *,
    window_ids: Iterable[str],
    variants: list[str],
    retained_ratio: float,
) -> dict[str, Any]:
    """Validate and summarize the paired four-method Table 4 grid."""
    window_ids = [str(window_id) for window_id in window_ids]
    validate_complete_grid(
        [
            {"window_id": row["window_id"], "method": row["variant"]}
            for row in rows
        ],
        window_ids,
        variants,
    )
    ppls = {
        variant: mean_window_perplexity(
            [row for row in rows if row["variant"] == variant]
        )
        for variant in variants
    }
    baseline = ppls["baseline"]
    results = [
        {
            "variant": variant,
            "display_name": _TABLE4_DISPLAY_NAMES[variant],
            "ppl": ppls[variant],
            "delta_ppl": ppls[variant] - baseline,
        }
        for variant in variants
    ]
    return {
        "baseline_ppl": baseline,
        "carvekv_ppl": ppls["carvekv"],
        "carvekv_delta_ppl": ppls["carvekv"] - baseline,
        "results": results,
        "windows": len(window_ids),
        "retained_ratio": retained_ratio,
    }


def _niah_key(row: dict[str, Any]) -> tuple[int, float, int, str]:
    return (
        int(row["context"]),
        float(row["depth"]),
        int(row["needle"]),
        str(row["protocol_version"]),
    )


def _niah_baseline_calibration(
    rows: list[dict[str, Any]],
    *,
    contexts: list[int],
    protocol_version: str,
    min_recall: float,
) -> dict[str, Any]:
    """Summarize whether full-cache recall meets the frozen protocol gate."""
    context_rows = []
    for context in contexts:
        selected = [
            row
            for row in rows
            if row["variant"] == "baseline"
            and int(row["context"]) == int(context)
            and row.get("protocol_version") == protocol_version
        ]
        if not selected:
            raise ValueError(f"missing baseline NIAH rows for context {context}")
        correct = sum(bool(row["hit"]) for row in selected)
        recall = correct / len(selected)
        context_rows.append(
            {
                "context": int(context),
                "correct": correct,
                "total": len(selected),
                "recall": recall,
                "passed": recall >= min_recall,
            }
        )
    return {
        "protocol_version": protocol_version,
        "minimum_recall": min_recall,
        "passed": all(row["passed"] for row in context_rows),
        "contexts": context_rows,
    }


def _require_niah_baseline_calibration(calibration: dict[str, Any]) -> None:
    """Stop compressed evaluation when the full-cache task is not calibrated."""
    if calibration["passed"]:
        return
    threshold = float(calibration["minimum_recall"])
    failed = ", ".join(
        f"ctx={row['context']}: {row['recall']:.1%}"
        for row in calibration["contexts"]
        if not row["passed"]
    )
    raise RuntimeError(
        f"full-cache NIAH calibration is below {threshold:.0%} ({failed}); "
        "compressed variants were not run"
    )


def _summarize_niah_rows(
    rows: list[dict[str, Any]],
    *,
    variants: list[str],
    contexts: list[int],
    protocol_version: str,
) -> list[dict[str, Any]]:
    """Compute raw, baseline-conditioned, and paired NIAH metrics."""
    filtered = [
        row for row in rows if row.get("protocol_version") == protocol_version
    ]
    baseline_by_context: dict[int, dict[tuple[int, float, int, str], dict[str, Any]]] = {}
    for context in contexts:
        baseline_rows = [
            row
            for row in filtered
            if row["variant"] == "baseline" and int(row["context"]) == int(context)
        ]
        baseline_index = {_niah_key(row): row for row in baseline_rows}
        if len(baseline_index) != len(baseline_rows) or not baseline_index:
            raise ValueError(f"invalid baseline NIAH grid for context {context}")
        baseline_by_context[int(context)] = baseline_index

    summary = []
    for variant in variants:
        item: dict[str, Any] = {"configuration": variant}
        for context in contexts:
            selected = [
                row
                for row in filtered
                if row["variant"] == variant and int(row["context"]) == int(context)
            ]
            selected_index = {_niah_key(row): row for row in selected}
            baseline_index = baseline_by_context[int(context)]
            if len(selected_index) != len(selected) or set(selected_index) != set(baseline_index):
                raise ValueError(
                    f"incomplete paired NIAH grid for {variant} at context {context}"
                )
            correct = sum(bool(row["hit"]) for row in selected)
            baseline_correct = sum(bool(row["hit"]) for row in baseline_index.values())
            conditioned_keys = [
                key for key, row in baseline_index.items() if bool(row["hit"])
            ]
            conditioned_correct = sum(
                bool(selected_index[key]["hit"]) for key in conditioned_keys
            )
            prefix = f"niah_{context}"
            item[f"{prefix}_recall"] = correct / len(selected)
            item[f"{prefix}_correct"] = correct
            item[f"{prefix}_total"] = len(selected)
            item[f"{prefix}_baseline_conditioned_recall"] = (
                conditioned_correct / len(conditioned_keys)
                if conditioned_keys
                else float("nan")
            )
            item[f"{prefix}_baseline_conditioned_correct"] = conditioned_correct
            item[f"{prefix}_baseline_conditioned_total"] = len(conditioned_keys)
            item[f"{prefix}_delta_vs_baseline"] = (
                correct - baseline_correct
            ) / len(selected)
        summary.append(item)
    return summary


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _progress(label: str, completed: int, expected: int, started: float) -> None:
    elapsed = time.perf_counter() - started
    remaining = None if completed == 0 else elapsed / completed * (expected - completed)
    eta = "unknown" if remaining is None else f"{remaining / 3600:.2f}h"
    print(
        f"{label} {completed}/{expected}; elapsed={elapsed / 3600:.2f}h; remaining={eta}",
        flush=True,
    )


def _clear_model_state(model: Any) -> None:
    model.clear_eviction_experiment_state()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _resolve_suffix_windows(out: Path, tokenizer: Any, *, resume: bool) -> list[dict[str, Any]]:
    """Create one immutable 50-window manifest; Table 3 uses its first 20 rows."""
    destination = out / "suffix_windows_50.json"
    parameters = {
        "dataset": "code-search-net/code_search_net",
        "config": "python",
        "split": "test",
        "text_field": "whole_func_string",
        "count": 50,
        "prefix_length": 4096,
        "suffix_length": 512,
        "stride": 512,
    }
    if destination.exists():
        if not resume:
            raise FileExistsError(destination)
        saved = json.loads(destination.read_text(encoding="utf-8"))
        if saved.get("parameters") != parameters:
            raise ValueError("existing suffix window manifest has different parameters")
        return saved["windows"]

    from datasets import load_dataset

    dataset = load_dataset(
        parameters["dataset"],
        parameters["config"],
        split=parameters["split"],
        streaming=True,
        trust_remote_code=False,
    )
    windows = deterministic_suffix_windows(
        dataset,
        tokenizer,
        text_field=parameters["text_field"],
        domain="codesearchnet-python-test",
        count=parameters["count"],
        prefix_length=parameters["prefix_length"],
        suffix_length=parameters["suffix_length"],
        stride=parameters["stride"],
    )
    atomic_write_json(destination, {"parameters": parameters, "windows": windows})
    return windows


def _evaluate_suffix_cell(
    *,
    model: Any,
    window: dict[str, Any],
    variant: str,
    device: str,
    score_queries: int,
    retained_ratio: float | None,
) -> dict[str, Any]:
    prefix_ids = list(window["prefix_ids"])
    suffix_ids = list(window["suffix_ids"])
    target = None
    if retained_ratio is None:
        metadata = configure_paper_variant(
            model,
            variant,
            target_cache_size=None,
            score_queries=score_queries,
        )
    else:
        if variant != "baseline":
            target = target_cache_entries(len(prefix_ids), retained_ratio, protected=20)
        metadata = configure_table4_variant(
            model,
            variant,
            target_cache_size=target,
            score_queries=score_queries,
        )
    cache = DynamicCache()
    prefix = torch.tensor([prefix_ids], dtype=torch.long, device=device)
    suffix = torch.tensor([suffix_ids], dtype=torch.long, device=device)
    started = time.perf_counter()
    with torch.inference_mode():
        prefix_output = model.model(
            input_ids=prefix,
            past_key_values=cache,
            use_cache=True,
            return_dict=True,
        )
        cache = prefix_output.past_key_values
        prefix_last_logits = model.lm_head(prefix_output.last_hidden_state[:, -1, :])
        stats = model.get_last_eviction_stats()
        lengths = cache_lengths(cache)
        if not lengths or len(set(lengths)) != 1:
            raise AssertionError(f"inconsistent physical cache lengths: {lengths}")
        physical_past = lengths[0]
        expected = len(prefix_ids) if target is None and variant == "baseline" else target
        if target is not None and physical_past != target:
            raise AssertionError(f"physical cache has {physical_past} entries; expected {target}")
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
        "variant": variant,
        "nll_sum": nll_sum,
        "scored_tokens": scored_tokens,
        "window_ppl": math.exp(nll_sum / scored_tokens),
        "physical_cache_tokens": physical_past,
        "target_cache_entries": target,
        "runtime_seconds": time.perf_counter() - started,
        "method_metadata": metadata,
        "eviction_stats": stats,
    }


def _table2_one_step_decode_ms(row: dict[str, Any]) -> float:
    """Read the cached one-token decode latency, including legacy records."""
    if "one_step_decode_ms" in row:
        return float(row["one_step_decode_ms"])
    return float(row["ttft_ms"])


def _table2_measure(model: Any, tokenizer: Any, context: int, device: str) -> dict[str, Any]:
    """Measure the legacy Table 2 quantities without materializing 64K vocab logits."""
    from comprehensive_evaluation import _SYS_CODE

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        input_ids = tokenizer(
            _SYS_CODE,
            return_tensors="pt",
            truncation=True,
            max_length=context + 10,
        ).input_ids[:, :context].to(device)
    actual = int(input_ids.shape[1])
    if actual != context:
        raise RuntimeError(f"system prompt yielded {actual}/{context} requested tokens")
    attention_mask = torch.ones_like(input_ids)
    cache = DynamicCache()

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    with _lazy_prefill_causal_mask(model):
        with torch.inference_mode():
            output = model.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                past_key_values=cache,
                use_cache=True,
                return_dict=True,
            )
            # Causal generation needs only the final prefill position's logits.
            final_logits = model.lm_head(output.last_hidden_state[:, -1:, :])
    end.record()
    torch.cuda.synchronize()
    prefill_ms = float(start.elapsed_time(end))
    peak_vram_gb = torch.cuda.max_memory_allocated() / 1024**3
    cache = output.past_key_values
    lengths = cache_lengths(cache)
    if not lengths or len(set(lengths)) != 1:
        raise AssertionError(f"inconsistent Table 2 cache lengths: {lengths}")
    kept = lengths[0]
    if hasattr(cache, "key_cache"):
        tensors = (*cache.key_cache, *cache.value_cache)
    else:
        tensors = tuple(tensor for layer in cache for tensor in layer[:2])
    kv_bytes = sum(tensor.numel() * tensor.element_size() for tensor in tensors)

    dummy = input_ids[:, -1:]
    decode_mask = torch.ones((1, kept + 1), dtype=torch.long, device=device)
    position_ids = torch.tensor([[actual]], dtype=torch.long, device=device)
    torch.cuda.synchronize()
    decode_start = torch.cuda.Event(enable_timing=True)
    decode_end = torch.cuda.Event(enable_timing=True)
    decode_start.record()
    with torch.inference_mode():
        decode_output = model.model(
            input_ids=dummy,
            attention_mask=decode_mask,
            position_ids=position_ids,
            past_key_values=cache,
            use_cache=True,
            return_dict=True,
        )
        decode_logits = model.lm_head(decode_output.last_hidden_state[:, -1:, :])
    decode_end.record()
    torch.cuda.synchronize()
    one_step_decode_ms = float(decode_start.elapsed_time(decode_end))
    # Keep the two projections inside the timed regions, then release them.
    del output, final_logits, decode_output, decode_logits, cache
    return {
        "input_len": actual,
        "kept_len": kept,
        "compress_ratio": kept / actual,
        "prefill_ms": prefill_ms,
        "one_step_decode_ms": one_step_decode_ms,
        "peak_vram_gb": peak_vram_gb,
        "kv_cache_gb": kv_bytes / 1024**3,
    }


def run_table2(model: Any, tokenizer: Any, args: argparse.Namespace, out: Path) -> None:
    protocol = PAPER_PROTOCOL["table2"]
    contexts = [4096] if args.smoke_test else protocol["contexts"]
    store = JsonlStore(
        out / "table2_raw.jsonl",
        key_fields=("context", "configuration"),
        resume=args.resume,
    )
    expected = len(contexts) * len(protocol["variants"])
    started = time.perf_counter()
    completed = len(store.records())
    for variant in protocol["variants"]:
        for context in contexts:
            key = {"context": context, "configuration": variant}
            if store.contains(key):
                continue
            metadata = configure_table2_variant(
                model,
                variant,
                context=context,
                score_queries=args.score_queries,
            )
            measurement = _table2_measure(model, tokenizer, context, args.device)
            if variant != "baseline":
                kept = int(measurement["kept_len"])
                lower = int(metadata["min_physical_entries"])
                upper = int(metadata["max_physical_entries"])
                if not lower <= kept <= upper:
                    raise AssertionError(
                        f"Table 2 physical cache {kept} is outside [{lower}, {upper}]"
                    )
            store.append({**key, **measurement, "method_metadata": metadata})
            completed += 1
            _clear_model_state(model)
            _progress("Table 2", completed, expected, started)

    rows = sorted(store.records(), key=lambda row: (row["context"], row["configuration"]))
    summary = [
        {
            "context": row["context"],
            "configuration": row["configuration"],
            "compress_percent": 100.0 * row["compress_ratio"],
            "prefill_ms": row["prefill_ms"],
            "one_step_decode_ms": _table2_one_step_decode_ms(row),
            "kv_cache_gb": row["kv_cache_gb"],
            "peak_vram_gb": row["peak_vram_gb"],
        }
        for row in rows
    ]
    atomic_write_json(out / "table2_summary.json", summary)
    _write_csv(out / "table2_summary.csv", summary)


def run_table3(
    model: Any,
    tokenizer: Any,
    windows: list[dict[str, Any]],
    args: argparse.Namespace,
    out: Path,
) -> None:
    from comprehensive_evaluation import _build_niah_prompt, _niah_generate_details

    required_niah_params = {"n_decoys", "hard_filler", "confusable_decoys"}
    missing_niah_params = required_niah_params.difference(
        inspect.signature(_build_niah_prompt).parameters
    )
    if missing_niah_params:
        raise RuntimeError(
            "stale comprehensive_evaluation.py: update it together with "
            "paper_tables_routed.py; missing NIAH parameters "
            + ", ".join(sorted(missing_niah_params))
        )

    protocol = PAPER_PROTOCOL["table3"]
    variants = protocol["variants"]
    if not variants or variants[0] != "baseline":
        raise ValueError("Table 3 NIAH requires baseline to be the first variant")
    suffix_windows = windows[: (1 if args.smoke_test else protocol["suffix"]["windows"])]
    ppl_store = JsonlStore(
        out / "table3_ppl_raw.jsonl",
        key_fields=("window_id", "variant"),
        resume=args.resume,
    )
    expected = len(suffix_windows) * len(variants)
    started = time.perf_counter()
    completed = len(ppl_store.records())
    for window in suffix_windows:
        for variant in variants:
            key = {"window_id": window["window_id"], "variant": variant}
            if ppl_store.contains(key):
                continue
            row = _evaluate_suffix_cell(
                model=model,
                window=window,
                variant=variant,
                device=args.device,
                score_queries=args.score_queries,
                retained_ratio=None,
            )
            ppl_store.append(row)
            completed += 1
            _clear_model_state(model)
            _progress("Table 3 suffix PPL", completed, expected, started)

    niah = protocol["niah"]
    contexts = [2048] if args.smoke_test else niah["contexts"]
    depths = [0.5] if args.smoke_test else niah["depths"]
    needles = niah["needles"][:1] if args.smoke_test else niah["needles"]
    niah_store = JsonlStore(
        out / "table3_niah_raw.jsonl",
        key_fields=NIAH_KEY_FIELDS,
        resume=args.resume,
    )
    expected_niah = len(variants) * len(contexts) * len(depths) * len(needles)
    started_niah = time.perf_counter()
    completed_niah = len(niah_store.records())
    def evaluate_niah_variants(selected_variants: list[str]) -> None:
        nonlocal completed_niah
        for variant in selected_variants:
            for context in contexts:
                for depth in depths:
                    for needle in needles:
                        key = {
                            "protocol_version": niah["protocol_version"],
                            "variant": variant,
                            "context": context,
                            "depth": depth,
                            "needle": needle,
                        }
                        if niah_store.contains(key):
                            continue
                        configure_paper_variant(
                            model, variant, score_queries=args.score_queries
                        )
                        context_ids, expected_answer = _build_niah_prompt(
                            tokenizer,
                            context,
                            needle,
                            depth,
                            torch.device(args.device),
                            n_decoys=int(niah["distractors"]),
                            hard_filler=bool(niah["hard_filler"]),
                            confusable_decoys=bool(niah["confusable_decoys"]),
                        )
                        started_cell = time.perf_counter()
                        prediction = _niah_generate_details(
                            model,
                            tokenizer,
                            context_ids,
                            expected_answer,
                            max_new=48,
                        )
                        niah_store.append(
                            {
                                **key,
                                **prediction,
                                "actual_prompt_tokens": int(context_ids.shape[1]),
                                "runtime_seconds": time.perf_counter() - started_cell,
                            }
                        )
                        completed_niah += 1
                        _clear_model_state(model)
                        _progress(
                            "Table 3 NIAH",
                            completed_niah,
                            expected_niah,
                            started_niah,
                        )

    evaluate_niah_variants(["baseline"])
    calibration = _niah_baseline_calibration(
        niah_store.records(),
        contexts=contexts,
        protocol_version=niah["protocol_version"],
        min_recall=float(niah["baseline_min_recall"]),
    )
    atomic_write_json(out / "table3_niah_baseline_calibration.json", calibration)
    _require_niah_baseline_calibration(calibration)
    evaluate_niah_variants(variants[1:])

    ppl_rows = ppl_store.records()
    niah_rows = niah_store.records()
    niah_summary = {
        row["configuration"]: row
        for row in _summarize_niah_rows(
            niah_rows,
            variants=variants,
            contexts=contexts,
            protocol_version=niah["protocol_version"],
        )
    }
    summary = []
    for variant in variants:
        selected_ppl = [row for row in ppl_rows if row["variant"] == variant]
        row: dict[str, Any] = {
            "configuration": variant,
            "suffix_ppl": mean_window_perplexity(selected_ppl),
            "ppl_windows": len(selected_ppl),
        }
        row.update(
            {
                key: value
                for key, value in niah_summary[variant].items()
                if key != "configuration"
            }
        )
        summary.append(row)
    atomic_write_json(out / "table3_summary.json", summary)
    _write_csv(out / "table3_summary.csv", summary)


def run_table4_ppl(
    model: Any,
    windows: list[dict[str, Any]],
    args: argparse.Namespace,
    out: Path,
) -> None:
    protocol = PAPER_PROTOCOL["table4"]["suffix"]
    selected_windows = windows[: (1 if args.smoke_test else protocol["windows"])]
    variants = protocol["variants"]
    store = JsonlStore(
        out / "table4_ppl_raw.jsonl",
        key_fields=("window_id", "variant"),
        resume=args.resume,
    )
    expected = len(selected_windows) * len(variants)
    started = time.perf_counter()
    completed = len(store.records())
    for window in selected_windows:
        for variant in variants:
            key = {"window_id": window["window_id"], "variant": variant}
            if store.contains(key):
                continue
            row = _evaluate_suffix_cell(
                model=model,
                window=window,
                variant=variant,
                device=args.device,
                score_queries=args.score_queries,
                retained_ratio=protocol["retained_ratio"],
            )
            store.append(row)
            completed += 1
            _clear_model_state(model)
            _progress("Table 4 suffix PPL", completed, expected, started)

    rows = store.records()
    summary = summarize_table4_ppl(
        rows,
        window_ids=[window["window_id"] for window in selected_windows],
        variants=variants,
        retained_ratio=protocol["retained_ratio"],
    )
    atomic_write_json(out / "table4_ppl_summary.json", summary)
    _write_csv(out / "table4_ppl_summary.csv", summary["results"])


def _routed_micro_kernel(
    *,
    c_kv: torch.Tensor,
    q_abs: torch.Tensor,
    q_pe: torch.Tensor,
    k_pe: torch.Tensor,
    w_uv: torch.Tensor,
    target: int,
    score_queries: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Synthetic MLA eviction kernel following the finalized routed policy."""
    from modeling_deepseek import (
        _aggregate_committee_scores,
        _effective_support_route,
        _quota_select_indices,
        _stratified_query_positions,
    )

    batch, seq_len, _ = c_kv.shape
    if batch != 1:
        raise ValueError("microbenchmark supports batch size 1")
    n_sink = min(SINK_TOKENS, seq_len)
    n_recent = min(RECENT_TOKENS, max(0, seq_len - n_sink))
    n_mid = seq_len - n_sink - n_recent
    protected = n_sink + n_recent
    original_keep = solve_original_keep_count(seq_len, target, protected, POOL_RATIO)
    n_mid_keep = original_keep - protected
    mid = c_kv[:, n_sink : seq_len - n_recent]
    mid_kpe = k_pe[:, :, n_sink : seq_len - n_recent]
    sample_pos = _stratified_query_positions(
        n_mid, min(score_queries, n_mid), c_kv.device
    )
    columns = torch.arange(n_mid, device=c_kv.device).unsqueeze(0)
    causal = columns > sample_pos.unsqueeze(1)
    scale = float((q_abs.shape[-1] + q_pe.shape[-1]) ** -0.5)
    committee = []
    for _ in SCORE_LAYERS:
        val_proj = torch.einsum("bnr,hdr->bhnd", mid, w_uv)
        val_norm = val_proj.norm(dim=-1).mean(dim=1)
        val_norm = val_norm / val_norm.mean(dim=-1, keepdim=True).clamp(min=1e-6)
        q_content = q_abs[:, :, n_sink : seq_len - n_recent][:, :, sample_pos]
        q_position = q_pe[:, :, n_sink : seq_len - n_recent][:, :, sample_pos]
        logits = (
            torch.matmul(q_content, mid.unsqueeze(1).transpose(-1, -2))
            + torch.matmul(q_position, mid_kpe.transpose(-1, -2))
        ) * scale
        logits = logits.masked_fill(causal[None, None], float("-inf"))
        col_sum = torch.softmax(logits.float(), dim=-1).to(c_kv.dtype).sum(dim=2)
        committee.append((col_sum * val_norm.unsqueeze(1)).mean(dim=1))
    global_score = _aggregate_committee_scores(committee, "rank_coverage")

    tail_count = min(score_queries, seq_len)
    q_start = seq_len - tail_count
    tail_logits = (
        torch.matmul(q_abs[:, :, q_start:], c_kv.unsqueeze(1).transpose(-1, -2))
        + torch.matmul(q_pe[:, :, q_start:], k_pe.transpose(-1, -2))
    ) * scale
    rows = torch.arange(q_start, seq_len, device=c_kv.device).unsqueeze(1)
    cols = torch.arange(seq_len, device=c_kv.device).unsqueeze(0)
    tail_logits = tail_logits.masked_fill((cols > rows)[None, None], float("-inf"))
    tail_full = torch.softmax(tail_logits.float(), dim=-1).to(c_kv.dtype).sum(dim=2).mean(dim=1)
    tail_mid = tail_full[:, n_sink : seq_len - n_recent]
    alpha, _, tail_quota = _effective_support_route(tail_mid, n_mid_keep)
    mid_keep = _quota_select_indices(tail_mid, global_score, tail_quota, n_mid_keep)
    sink_idx = torch.arange(n_sink, device=c_kv.device).unsqueeze(0)
    recent_idx = torch.arange(seq_len - n_recent, seq_len, device=c_kv.device).unsqueeze(0)
    keep = torch.cat([sink_idx, mid_keep + n_sink, recent_idx], dim=1).sort(dim=-1).values

    # Match production soft eviction: four evicted originals become one super token.
    all_mid = torch.arange(n_sink, seq_len - n_recent, device=c_kv.device)
    selected = torch.zeros(seq_len, dtype=torch.bool, device=c_kv.device)
    selected[keep[0]] = True
    evicted = all_mid[~selected[all_mid]]
    n_super = evicted.numel() // POOL_RATIO
    evicted = evicted[: n_super * POOL_RATIO]
    rank_tail = torch.argsort(torch.argsort(tail_mid[0], stable=True), stable=True).float()
    rank_global = torch.argsort(torch.argsort(global_score[0], stable=True), stable=True).float()
    denom = max(1, n_mid - 1)
    pool_score = alpha * rank_tail / denom + (1.0 - alpha) * rank_global / denom
    evicted_relative = evicted - n_sink
    weights = torch.softmax(
        pool_score[evicted_relative].view(n_super, POOL_RATIO) / 0.1,
        dim=-1,
    )
    super_c = (
        c_kv[:, evicted].view(1, n_super, POOL_RATIO, -1)
        * weights.view(1, n_super, POOL_RATIO, 1)
    ).sum(dim=2)
    super_kpe = k_pe[:, :, evicted].view(1, 1, n_super, POOL_RATIO, -1).mean(dim=3)
    kept_c = c_kv[:, keep[0]]
    kept_kpe = k_pe[:, :, keep[0]]
    output_c = torch.cat([kept_c, super_c], dim=1)
    output_kpe = torch.cat([kept_kpe, super_kpe], dim=2)
    if output_c.shape[1] != target or output_kpe.shape[2] != target:
        raise AssertionError(
            f"routed microbenchmark produced {output_c.shape[1]} entries; expected {target}"
        )
    return output_c, output_kpe


def _profile_cuda(fn: Any, *, warmups: int, repeats: int) -> tuple[float, float]:
    for _ in range(warmups):
        with torch.inference_mode():
            result = fn()
        del result
    torch.cuda.synchronize()
    times = []
    peak_mb = 0.0
    for _ in range(repeats):
        torch.cuda.reset_peak_memory_stats()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        with torch.inference_mode():
            result = fn()
        end.record()
        torch.cuda.synchronize()
        times.append(float(start.elapsed_time(end)))
        peak_mb = max(peak_mb, torch.cuda.max_memory_allocated() / 1024**2)
        del result
    return sum(times) / len(times), peak_mb


def run_table4_micro(args: argparse.Namespace, out: Path) -> None:
    if args.device != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Table 4 latency/memory requires one CUDA GPU")
    protocol = PAPER_PROTOCOL["table4"]["microbenchmark"]
    contexts = [512] if args.smoke_test else protocol["contexts"]
    warmups = 1 if args.smoke_test else protocol["warmups"]
    repeats = 1 if args.smoke_test else protocol["repeats"]
    store = JsonlStore(
        out / "table4_micro_raw.jsonl", key_fields=("context",), resume=args.resume
    )
    for context in contexts:
        if store.contains({"context": context}):
            continue
        seed_everything(args.seed + context)
        target = target_cache_entries(context, protocol["retained_ratio"], protected=20)
        dtype = torch.float16
        c_kv = torch.randn(1, context, 512, device="cuda", dtype=dtype)
        q_abs = torch.randn(1, 16, context, 512, device="cuda", dtype=dtype)
        q_pe = torch.randn(1, 16, context, 64, device="cuda", dtype=dtype)
        k_pe = torch.randn(1, 1, context, 64, device="cuda", dtype=dtype)
        w_uv = torch.randn(16, 128, 512, device="cuda", dtype=dtype).mul_(0.02)
        fn = lambda: _routed_micro_kernel(
            c_kv=c_kv,
            q_abs=q_abs,
            q_pe=q_pe,
            k_pe=k_pe,
            w_uv=w_uv,
            target=target,
            score_queries=args.score_queries,
        )
        latency_ms, peak_mb = _profile_cuda(fn, warmups=warmups, repeats=repeats)
        input_mb = sum(
            tensor.numel() * tensor.element_size()
            for tensor in (c_kv, q_abs, q_pe, k_pe, w_uv)
        ) / 1024**2
        store.append(
            {
                "context": context,
                "target_cache_entries": target,
                "retained_ratio": target / context,
                "latency_ms_mean": latency_ms,
                "peak_memory_mb_max": peak_mb,
                "input_memory_mb": input_mb,
                "warmups": warmups,
                "repeats": repeats,
                "dtype": "fp16",
                "strategy": "CarveKV (effective-support routed)",
            }
        )
        del c_kv, q_abs, q_pe, k_pe, w_uv
        gc.collect()
        torch.cuda.empty_cache()
        print(f"Table 4 microbenchmark {context} tokens complete", flush=True)
    rows = sorted(store.records(), key=lambda row: row["context"])
    atomic_write_json(out / "table4_micro_summary.json", rows)
    _write_csv(out / "table4_micro_summary.csv", rows)


def _write_consolidated(out: Path) -> None:
    names = (
        "table2_summary",
        "table3_summary",
        "table4_ppl_summary",
        "table4_micro_summary",
    )
    combined = {}
    for name in names:
        path = out / f"{name}.json"
        if path.exists():
            combined[name] = json.loads(path.read_text(encoding="utf-8"))
    atomic_write_json(out / "paper_table_values.json", combined)


def run(args: argparse.Namespace) -> int:
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; check the AutoDL GPU allocation")
    set_hf_endpoint(args.hf_endpoint)
    seed_everything(args.seed)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {
        **collect_environment(args.model_path),
        "parameters": vars(args),
        "protocol": PAPER_PROTOCOL,
        "algorithm": {
            "name": "effective_support_routed",
            "score_layers": SCORE_LAYERS,
            "decision_layer": DECISION_LAYER,
            "score_queries": args.score_queries,
            "committee_aggregation": "rank_coverage",
            "query_sampling": "prompt_wide_stratified",
            "tail_routing": "effective_support_quota",
            "pool_ratio": POOL_RATIO,
        },
        "figure3": "excluded_already_completed_four_task_confirmatory_run",
    }
    manifest_path = out / "manifest.json"
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not args.resume:
            raise FileExistsError(manifest_path)
        if existing.get("protocol") != PAPER_PROTOCOL:
            raise ValueError("existing output directory has a different protocol")
        if existing.get("parameters") != vars(args):
            raise ValueError(
                "existing output directory has different CLI parameters; use a new directory"
            )
    else:
        atomic_write_json(manifest_path, manifest)

    need_model = any(section in args.sections for section in ("table2", "table3", "table4"))
    model = tokenizer = None
    windows = None
    if need_model:
        model, tokenizer = load_local_model(
            args.model_path, dtype=args.dtype, device=args.device
        )
    if "table2" in args.sections:
        run_table2(model, tokenizer, args, out)
    if "table3" in args.sections or "table4" in args.sections:
        windows = _resolve_suffix_windows(out, tokenizer, resume=args.resume)
    if "table3" in args.sections:
        run_table3(model, tokenizer, windows, args, out)
    if "table4" in args.sections:
        run_table4_ppl(model, windows, args, out)

    if model is not None:
        del model, tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if "table4" in args.sections:
        run_table4_micro(args, out)
    _write_consolidated(out)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default=".")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--sections",
        nargs="+",
        choices=("table2", "table3", "table4"),
        default=["table2", "table3", "table4"],
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=("bf16", "fp16"), default="bf16")
    parser.add_argument("--score-queries", type=int, default=SCORE_QUERIES)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--hf-endpoint", default=None)
    parser.add_argument(
        "--resume", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run one tiny cell per section to validate the environment only.",
    )
    return parser


if __name__ == "__main__":
    raise SystemExit(run(build_parser().parse_args()))
