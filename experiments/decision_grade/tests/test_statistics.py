import math

import pytest

from experiments.decision_grade.statistics import bootstrap_mean_ci, describe


def test_bootstrap_is_reproducible():
    first = bootstrap_mean_ci([1.0, 2.0, 3.0], seed=7, n_resamples=500)
    second = bootstrap_mean_ci([1.0, 2.0, 3.0], seed=7, n_resamples=500)
    assert first == second


def test_describe_includes_required_statistics():
    result = describe([1, 2, 3, 4], seed=7, n_resamples=100)
    required = {
        "count", "mean", "std", "median", "p10", "p25", "p75", "p90",
        "ci95_low", "ci95_high",
    }
    assert required <= result.keys()
    assert result["count"] == 4
    assert result["mean"] == pytest.approx(2.5)
    assert math.isfinite(result["ci95_low"])


def test_singleton_has_zero_spread_and_degenerate_ci():
    result = describe([4.25], seed=11, n_resamples=50)
    assert result["std"] == 0.0
    assert result["ci95_low"] == 4.25
    assert result["ci95_high"] == 4.25


def test_empty_statistics_raise_value_error():
    with pytest.raises(ValueError, match="at least one"):
        describe([], seed=1)

