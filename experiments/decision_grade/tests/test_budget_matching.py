from types import SimpleNamespace

import pytest

from experiments.decision_grade.model_adapter import (
    COMPRESSED_METHODS,
    assert_matched_budget,
    configure_method,
    solve_original_keep_count,
    target_cache_entries,
)


@pytest.mark.parametrize(
    "seq_len,target,pool",
    [(100, 60, 4), (4096, 2458, 4), (128, 96, 0), (33, 25, 3)],
)
def test_original_budget_reaches_physical_target(seq_len, target, pool):
    original = solve_original_keep_count(seq_len, target, protected=20, pool_ratio=pool)
    super_count = 0 if pool == 0 else (seq_len - original) // pool
    assert original + super_count == target
    assert original >= min(seq_len, 20)


def test_target_cache_entries_rounds_once_and_respects_protected_tokens():
    assert target_cache_entries(101, 0.60, protected=20) == 61
    assert target_cache_entries(10, 0.10, protected=20) == 10
    assert target_cache_entries(24, 0.60, protected=20) == 21


def test_unreachable_physical_target_raises():
    with pytest.raises(ValueError, match="cannot realize"):
        solve_original_keep_count(100, 10, protected=20, pool_ratio=4)


def test_budget_assertion_checks_every_layer():
    stats = {"final_cache_lengths": [60, 60, 60], "target_cache_entries": 60}
    assert_matched_budget(stats, expected=60)
    with pytest.raises(AssertionError, match="layer"):
        assert_matched_budget({"final_cache_lengths": [60, 59]}, expected=60)


class _FakeModel:
    def __init__(self):
        self.calls = []

    def configure_eviction_experiment(self, **kwargs):
        self.calls.append(kwargs)


@pytest.mark.parametrize("method", sorted(COMPRESSED_METHODS))
def test_configure_method_passes_exact_target(method):
    model = _FakeModel()
    metadata = configure_method(model, method, target_entries=60, score_queries=128)
    assert model.calls[-1]["target_cache_size"] == 60
    assert metadata["method"] == method


def test_full_cache_disables_eviction():
    model = _FakeModel()
    configure_method(model, "full_cache", target_entries=None)
    assert model.calls[-1]["enabled"] is False


def test_budget_diagnostics_are_opt_in():
    model = _FakeModel()
    metadata = configure_method(
        model,
        "effective_support_routed",
        target_entries=None,
        collect_budget_diagnostics=True,
    )
    assert model.calls[-1]["collect_budget_diagnostics"] is True
    assert metadata["collect_budget_diagnostics"] is True
