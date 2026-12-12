import pytest

from experiments.decision_grade.baseline_compatibility import (
    compatibility_records,
    validate_compatibility_records,
    write_compatibility_report,
)


def test_in_house_snapkv_is_never_labeled_official():
    records = compatibility_records()
    snapkv = next(row for row in records if row["baseline"] == "snapkv_mla_adapted")
    assert snapkv["implementation_kind"] == "in_house_adaptation"
    assert snapkv["display_name"] == "SnapKV-style MLA adaptation"
    assert snapkv["official_implementation"] is False


def test_xkv_and_lca_have_explicit_reproducibility_statuses():
    records = {row["baseline"]: row for row in compatibility_records()}
    assert records["xkv"]["status"] == "external_reproduction_required"
    assert records["xkv"]["mla_native"] is True
    assert records["lca"]["status"] == "not_runnable_no_official_code"
    assert records["lca"]["include_numeric_result"] is False


def test_validation_rejects_unofficial_method_labeled_official():
    rows = compatibility_records()
    rows[0] = {**rows[0], "official_implementation": True,
               "implementation_kind": "in_house_adaptation"}
    with pytest.raises(ValueError, match="official"):
        validate_compatibility_records(rows)


def test_report_serializes_unavailable_baselines_without_scores(tmp_path):
    write_compatibility_report(tmp_path)
    table = (tmp_path / "table_baseline_comparison.csv").read_text(encoding="utf-8")
    report = (tmp_path / "baseline_compatibility.md").read_text(encoding="utf-8")
    assert "xkv" in table
    assert "external_reproduction_required" in table
    assert "LCA" in report
