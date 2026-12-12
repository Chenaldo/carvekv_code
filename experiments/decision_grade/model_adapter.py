"""Narrow adapter between experiment names and the instrumented model."""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, Optional


METHODS = (
    "full_cache",
    "carvekv",
    "hard_eviction",
    "single_l6",
    "single_l12",
    "fixed_ratio",
    "snapkv_mla_adapted",
    "h2o_mla_adapted",
    "streamingllm",
    "tail_hybrid_020",
    "tail_hybrid_035",
    "tail_hybrid_050",
    "tail_hybrid_065",
    "tail_hybrid_080",
    "tail_hybrid_100",
    "rope_rank_mean",
    "rope_rank_coverage",
    "effective_support_routed",
    "routed_global_only",
    "routed_tail_only",
    "routed_fixed_quota",
    "routed_rank_mean",
    "routed_single_l16",
    "routed_no_pooling",
    "snapkv_mla_smoothed",
)
COMPRESSED_METHODS = frozenset(METHODS) - {"full_cache"}


def target_cache_entries(seq_len: int, retained_ratio: float, protected: int) -> int:
    """Return the rounded physical cache target for one prompt."""
    if seq_len < 0:
        raise ValueError("seq_len must be non-negative")
    if not 0.0 < retained_ratio <= 1.0:
        raise ValueError("retained_ratio must be in (0, 1]")
    target = int(math.floor(seq_len * retained_ratio + 0.5))
    protected = min(seq_len, protected)
    minimum_shared = protected + (seq_len - protected) // 4
    return min(seq_len, max(minimum_shared, target))


def solve_original_keep_count(
    seq_len: int,
    target: int,
    protected: int,
    pool_ratio: int,
) -> int:
    """Solve ``kept + floor(evicted/pool_ratio) == target`` exactly.

    ``pool_ratio == 0`` represents hard eviction without super tokens.
    """
    protected = min(seq_len, max(0, int(protected)))
    if not protected <= target <= seq_len:
        raise ValueError(
            f"cannot realize target {target} for sequence {seq_len} with "
            f"{protected} protected tokens"
        )
    if pool_ratio <= 0:
        return target
    for original in range(protected, seq_len + 1):
        physical = original + (seq_len - original) // pool_ratio
        if physical == target:
            return original
    raise ValueError(
        f"cannot realize physical target {target} for sequence {seq_len} "
        f"with pool_ratio={pool_ratio}"
    )


def configure_method(
    model: Any,
    method: str,
    target_entries: Optional[int],
    score_queries: int = 512,
    collect_budget_diagnostics: bool = False,
) -> Dict[str, Any]:
    """Configure one named method without exposing model-internal attributes."""
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; choose from {', '.join(METHODS)}")

    common = {
        "enabled": method != "full_cache",
        "method": method,
        "target_cache_size": target_entries,
        "score_queries": int(score_queries),
    }
    if collect_budget_diagnostics:
        common["collect_budget_diagnostics"] = True
    model.configure_eviction_experiment(**common)
    metadata = dict(common)
    tail_weights = {
        "tail_hybrid_020": 0.20,
        "tail_hybrid_035": 0.35,
        "tail_hybrid_050": 0.50,
        "tail_hybrid_065": 0.65,
        "tail_hybrid_080": 0.80,
        "tail_hybrid_100": 1.00,
    }
    tail_lambda = tail_weights.get(method, 0.0)
    metadata.update({
        "uses_tail_residual": method in tail_weights,
        "tail_lambda": tail_lambda,
        "tail_window_queries": int(score_queries),
        "tail_fusion": "percentile_rank" if tail_lambda > 0.0 else "disabled",
    })
    if method in tail_weights:
        metadata.update({
            "uses_decoupled_rope_logits": True,
            "persistent_expanded_kv": False,
        })
    rope_committee = {
        "rope_rank_mean": "rank_mean",
        "rope_rank_coverage": "rank_coverage",
    }
    if method in rope_committee:
        metadata.update({
            "uses_rope_complete_committee": True,
            "query_sampling": "prompt_wide_stratified",
            "committee_aggregation": rope_committee[method],
            "uses_decoupled_rope_logits": True,
            "persistent_expanded_kv": False,
        })
    if method == "effective_support_routed" or method.startswith("routed_"):
        metadata.update({
            "uses_effective_support_router": True,
            "uses_rope_complete_committee": True,
            "query_sampling": "prompt_wide_stratified",
            "committee_aggregation": "rank_coverage",
            "tail_fusion": "effective_support_quota",
            "uses_decoupled_rope_logits": True,
            "shared_latent_mask": True,
            "persistent_expanded_kv": False,
        })
        metadata.update({
            "committee_aggregation": "rank_mean" if method == "routed_rank_mean" else "rank_coverage",
            "score_layers": [16] if method == "routed_single_l16" else [4, 6, 8, 12, 16],
            "decision_layer": 16,
            "pool_ratio": 0 if method == "routed_no_pooling" else 4,
            "fixed_tail_fraction": {"routed_global_only": 0.0, "routed_tail_only": 1.0,
                                    "routed_fixed_quota": 0.5}.get(method),
        })
    if method == "snapkv_mla_smoothed":
        metadata.update({"adaptation": "In-house head-mean MLA observation-window scoring with prefix avg-pool smoothing",
                         "score_smoothing_kernel": 5, "official_implementation": False,
                         "decision_layer": 16, "recent_ratio": 0.10,
                         "shared_latent_mask": True, "persistent_expanded_kv": False})
    if method == "snapkv_mla_adapted":
        metadata["adaptation"] = (
            "SnapKV-style observation-window scoring applied directly to MLA "
            "latent content and RoPE-key cache tracks"
        )
        metadata.update({
            "observation_window_queries": int(score_queries),
            "uses_absorbed_content_logits": True,
            "uses_decoupled_rope_logits": True,
            "shared_latent_mask": True,
            "persistent_expanded_kv": False,
        })
    if method == "h2o_mla_adapted":
        metadata["adaptation"] = (
            "H2O-style prompt-wide accumulated-attention scoring applied "
            "directly to MLA latent content and RoPE-key cache tracks"
        )
        metadata.update({
            "heavy_hitter_queries": int(score_queries),
            "query_sampling": "prompt_wide_stratified",
            "uses_absorbed_content_logits": True,
            "uses_decoupled_rope_logits": True,
            "shared_latent_mask": True,
            "persistent_expanded_kv": False,
        })
    return metadata


def cache_lengths(past_key_values: Any) -> list[int]:
    """Read physical lengths from a Transformers cache or legacy tuple cache."""
    if hasattr(past_key_values, "key_cache"):
        return [int(tensor.shape[-2]) for tensor in past_key_values.key_cache]
    return [int(layer[0].shape[-2]) for layer in past_key_values]


def assert_matched_budget(stats: Dict[str, Any], expected: int) -> None:
    """Reject a compressed result if any populated layer misses the target."""
    lengths: Iterable[int] = stats.get("final_cache_lengths", ())
    lengths = list(lengths)
    if not lengths:
        raise AssertionError("no per-layer physical cache lengths were recorded")
    for layer_idx, length in enumerate(lengths):
        if int(length) != int(expected):
            raise AssertionError(
                f"layer {layer_idx} has physical cache length {length}; expected {expected}"
            )
