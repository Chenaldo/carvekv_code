import csv

import pytest

from experiments.decision_grade.longbench_compression_curve import (
    CurveProtocol,
    build_expected_keys,
    physical_cache_bytes_from_lengths,
    summarize_curve,
    validate_curve_grid,
    validate_matched_physical_budgets,
)


def _selected(tasks):
    return {task: [{"_id": f"{task}-0"}] for task in tasks}


def _complete_records(protocol, selected):
    rows = []
    for task, samples in selected.items():
        for sample in samples:
            rows.append({
                "task": task,
                "sample_id": sample["_id"],
                "method": "full_cache",
                "retention_percent": 100,
                "score": 15.0,
                "effective_context_tokens": 100,
                "target_cache_entries": 100,
                "final_cache_entries": 100,
                "physical_cache_bytes": 1000,
                "runtime_seconds": 1.0,
            })
            for retention in protocol.retention_percents:
                for method_index, method in enumerate(protocol.methods):
                    rows.append({
                        "task": task,
                        "sample_id": sample["_id"],
                        "method": method,
                        "retention_percent": retention,
                        "score": retention / 10 + method_index,
                        "effective_context_tokens": 100,
                        "target_cache_entries": retention,
                        "final_cache_entries": retention,
                        "physical_cache_bytes": retention * 10,
                        "runtime_seconds": 1.0,
                    })
    return rows


def test_protocol_matches_the_approved_880_record_curve():
    protocol = CurveProtocol()
    assert len(protocol.tasks) == 8
    assert protocol.samples_per_task == 10
    assert protocol.retention_percents == (40, 50, 60, 70, 80)
    assert protocol.methods == (
        "effective_support_routed",
        "snapkv_mla_adapted",
    )
    assert protocol.expected_records == 8 * 10 * (5 * 2 + 1) == 880


def test_expected_grid_runs_full_cache_once_per_sample():
    protocol = CurveProtocol(tasks=("qasper",), samples_per_task=1)
    selected = _selected(protocol.tasks)
    expected = build_expected_keys(selected, protocol)
    full = [key for key in expected if key[2] == "full_cache"]
    compressed = [key for key in expected if key[2] != "full_cache"]
    assert full == [("qasper", "qasper-0", "full_cache", 100)]
    assert len(compressed) == 10


def test_grid_and_matched_budget_validation_reject_bad_records():
    protocol = CurveProtocol(
        tasks=("qasper",), samples_per_task=1, retention_percents=(40,)
    )
    selected = _selected(protocol.tasks)
    rows = _complete_records(protocol, selected)
    assert validate_curve_grid(rows, selected, protocol) == 3
    validate_matched_physical_budgets(rows, protocol)

    with pytest.raises(RuntimeError, match="incomplete"):
        validate_curve_grid(rows[:-1], selected, protocol)
    rows[-1]["physical_cache_bytes"] += 2
    with pytest.raises(RuntimeError, match="physical cache bytes differ"):
        validate_matched_physical_budgets(rows, protocol)


def test_summary_writes_task_macro_and_pareto_curve_files(tmp_path):
    protocol = CurveProtocol(
        tasks=("qasper", "gov_report"),
        samples_per_task=1,
        retention_percents=(40, 50),
    )
    rows = _complete_records(protocol, _selected(protocol.tasks))
    summarize_curve(tmp_path, rows, protocol)

    task_rows = list(csv.DictReader(
        (tmp_path / "table_compression_curve.csv").open(encoding="utf-8")
    ))
    macro_rows = list(csv.DictReader(
        (tmp_path / "macro_compression_curve.csv").open(encoding="utf-8")
    ))
    assert len(task_rows) == len(protocol.tasks) * (1 + 2 * 2)
    assert len(macro_rows) == 1 + 2 * 2
    assert {row["scope"] for row in macro_rows} == {"2_task_macro"}
    assert any(row["is_pareto"] == "True" for row in macro_rows)
    assert (tmp_path / "compression_curve.pdf").stat().st_size > 0


def test_physical_bytes_use_actual_lengths_and_mla_storage_width():
    assert physical_cache_bytes_from_lengths(
        [40, 40, 40], latent_width=512, rope_width=64, element_size=2
    ) == 3 * 40 * (512 + 64) * 2
