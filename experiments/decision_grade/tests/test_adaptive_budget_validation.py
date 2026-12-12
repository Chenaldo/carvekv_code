import pytest
import torch

from modeling_deepseek import DeepseekV2Attention
from experiments.decision_grade.adaptive_budget_validation import (
    match_equal_average_physical_budget,
    summarize_validation_rows,
)
from experiments.decision_grade.model_adapter import solve_original_keep_count


def test_adaptive_budget_diagnostics_expose_knee_coverage_and_score_mass():
    details = DeepseekV2Attention._adaptive_budget_diagnostics(
        torch.tensor([[4.0, 3.0, 2.0, 1.0]]),
        coverage_floor=0.75,
        min_keep=0.25,
        max_keep=1.0,
    )

    assert details["knee_k"] == 2
    assert details["coverage_k"] == 2
    assert details["unclamped_keep"] == 2
    assert details["keep_k"] == 2
    assert details["active_clamp"] == "none"
    assert details["normalized_score_mass"] == pytest.approx(
        [0.5, 1.0 / 3.0, 1.0 / 6.0, 0.0]
    )
    assert details["cumulative_score_mass"] == pytest.approx(
        [0.5, 5.0 / 6.0, 1.0, 1.0]
    )


def test_adaptive_budget_diagnostics_report_lower_clamp_without_changing_rule():
    details = DeepseekV2Attention._adaptive_budget_diagnostics(
        torch.tensor([[10.0, 0.0, 0.0, 0.0]]),
        coverage_floor=0.85,
        min_keep=0.50,
        max_keep=1.0,
    )
    assert details["unclamped_keep"] == 1
    assert details["keep_k"] == 2
    assert details["active_clamp"] == "min"


def test_equal_average_fixed_budget_matches_physical_retention_with_exact_targets():
    match = match_equal_average_physical_budget(
        sequence_lengths=[100, 120, 140],
        adaptive_physical_entries=[61, 72, 81],
        protected_tokens=20,
        pool_ratio=4,
        tolerance=0.005,
    )

    assert match["absolute_mean_retention_error"] <= 0.005
    for seq_len, target in zip([100, 120, 140], match["target_entries"]):
        original = solve_original_keep_count(
            seq_len, target, protected=20, pool_ratio=4
        )
        assert original + (seq_len - original) // 4 == target


def test_equal_average_match_rejects_unpaired_inputs():
    with pytest.raises(ValueError, match="paired"):
        match_equal_average_physical_budget(
            sequence_lengths=[100],
            adaptive_physical_entries=[60, 70],
            protected_tokens=20,
            pool_ratio=4,
        )


def test_adaptive_validation_summary_is_paired_and_uses_physical_retention():
    rows = [
        {"window_id": "a", "condition": "full_cache", "nll_sum": 2.0,
         "scored_tokens": 2, "physical_cache_tokens": 100,
         "logical_prefix_tokens": 100},
        {"window_id": "a", "condition": "adaptive", "nll_sum": 2.2,
         "scored_tokens": 2, "physical_cache_tokens": 61,
         "logical_prefix_tokens": 100},
        {"window_id": "a", "condition": "fixed_equal_average", "nll_sum": 2.4,
         "scored_tokens": 2, "physical_cache_tokens": 60,
         "logical_prefix_tokens": 100},
        {"window_id": "b", "condition": "full_cache", "nll_sum": 4.0,
         "scored_tokens": 2, "physical_cache_tokens": 120,
         "logical_prefix_tokens": 120},
        {"window_id": "b", "condition": "adaptive", "nll_sum": 4.4,
         "scored_tokens": 2, "physical_cache_tokens": 72,
         "logical_prefix_tokens": 120},
        {"window_id": "b", "condition": "fixed_equal_average", "nll_sum": 4.2,
         "scored_tokens": 2, "physical_cache_tokens": 72,
         "logical_prefix_tokens": 120},
    ]

    summary = summarize_validation_rows(rows)
    by_condition = {row["condition"]: row for row in summary}

    assert by_condition["adaptive"]["mean_physical_retention"] == pytest.approx(0.605)
    assert by_condition["fixed_equal_average"]["paired_mean_nll_delta_vs_adaptive"] == pytest.approx(0.0)
    assert by_condition["full_cache"]["windows"] == 2
