import pytest

from experiments.decision_grade.long_context_niah import (
    CONDITIONS,
    CONTEXTS,
    DEPTHS,
    NEEDLES,
    condition_configuration,
    expected_keys,
    summarize_niah_rows,
)


def test_default_long_context_niah_grid_reaches_64k_and_100_trials_per_cell():
    assert CONTEXTS == (4096, 8192, 16384, 32768, 65536)
    assert len(DEPTHS) == 5
    assert len(NEEDLES) == 20
    assert len(expected_keys(CONTEXTS, DEPTHS, NEEDLES, CONDITIONS)) == 2500


def test_condition_mapping_keeps_adaptive_budget_unfixed():
    adaptive = condition_configuration("carvekv_adaptive", 4096)
    fixed = condition_configuration("carvekv_fixed_60", 4096)

    assert adaptive == ("effective_support_routed", None)
    assert fixed[0] == "effective_support_routed"
    assert fixed[1] == 2458


def test_niah_summary_groups_context_and_condition():
    rows = [
        {"context": 4096, "depth": depth, "needle": needle,
         "condition": condition, "hit": hit,
         "physical_cache_tokens": physical}
        for condition, physical, hits in (
            ("full_cache", 4096, [True, True]),
            ("carvekv_adaptive", 2600, [True, False]),
        )
        for (depth, needle), hit in zip(((0.1, 11111), (0.9, 22222)), hits)
    ]

    summary = summarize_niah_rows(rows)
    by_condition = {row["condition"]: row for row in summary}
    assert by_condition["full_cache"]["recall"] == pytest.approx(1.0)
    assert by_condition["carvekv_adaptive"]["recall"] == pytest.approx(0.5)
    assert by_condition["carvekv_adaptive"]["mean_physical_retention"] == pytest.approx(2600 / 4096)


def test_niah_expected_keys_include_protocol_identity():
    keys = expected_keys([4096], [0.5], [12345], ["full_cache"])
    assert keys == {(4096, 0.5, 12345, "full_cache", "long_context_v1")}


def test_niah_reports_conditioned_recall_and_depths():
    rows = [dict(context=16384, depth=d, needle=n, condition=m, hit=hit,
                 physical_cache_tokens=16384 if m == "full_cache" else 9830)
            for d, n, baseline, compressed in ((.1, 11111, True, False), (.9, 22222, False, True))
            for m, hit in (("full_cache", baseline), ("carvekv_fixed_60", compressed))]
    result = {r["condition"]: r for r in summarize_niah_rows(rows)}
    compressed = result["carvekv_fixed_60"]
    assert compressed["baseline_conditioned_total"] == 1
    assert compressed["baseline_conditioned_recall"] == 0
    assert compressed["recall_by_depth"] == {"0.1": 0.0, "0.9": 1.0}
