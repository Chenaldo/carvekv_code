import json

import pytest

from experiments.decision_grade.longbench_matched_budget import (
    deterministic_generation_kwargs,
    summarize,
    subset_label,
    validate_longbench_grid,
)
from experiments.decision_grade.protocols import resolve_protocol


def _selected():
    return {"qasper": [{"_id": "a"}, {"_id": "b"}],
            "hotpotqa": [{"_id": "c"}, {"_id": "d"}]}


def test_time_bounded_longbench_protocol_has_1024_predictions():
    protocol = resolve_protocol("longbench")
    assert protocol.samples_per_task == 16
    assert protocol.expected_records == 1024
    assert "16 examples per task" in subset_label(protocol)
    assert "8192-token cap" in subset_label(protocol)


def test_review_scale_longbench_has_2304_predictions_and_six_task_label():
    protocol = resolve_protocol("longbench", review_scale=True)
    assert protocol.expected_records == 2304
    assert "six-task subset" in subset_label(protocol).lower()
    assert "64 examples per task" in subset_label(protocol)


def test_full_scale_label_does_not_claim_full_longbench_suite():
    protocol = resolve_protocol("longbench", full_scale=True)
    assert "eight-task subset" in subset_label(protocol).lower()


def test_longbench_grid_rejects_missing_and_duplicate_predictions():
    selected = _selected(); methods = ("full_cache", "carvekv")
    rows = [{"task": task, "sample_id": row["_id"], "method": method}
            for task, samples in selected.items() for row in samples for method in methods]
    assert validate_longbench_grid(rows, selected, methods) == 8
    with pytest.raises(RuntimeError, match="incomplete"):
        validate_longbench_grid(rows[:-1], selected, methods)
    with pytest.raises(RuntimeError, match="duplicate"):
        validate_longbench_grid(rows + [rows[0]], selected, methods)


def test_latex_table_visibly_labels_the_stratified_subset(tmp_path):
    prediction = tmp_path / "predictions" / "full_cache" / "qasper.jsonl"
    prediction.parent.mkdir(parents=True)
    prediction.write_text(json.dumps({"score": 1.0}) + "\n", encoding="utf-8")
    summarize(
        tmp_path, ["full_cache"], ["qasper"],
        {"qasper": {"category": "qa"}},
        {"label": "Stratified LongBench eight-task subset (16 examples per task)"},
    )
    latex = (tmp_path / "scores.tex").read_text(encoding="utf-8")
    assert "\\multicolumn" in latex
    assert "16 examples per task" in latex


def test_summary_scope_and_latex_header_follow_the_active_task_count(tmp_path):
    tasks = ["qasper", "hotpotqa", "gov_report", "qmsum", "lcc", "repobench-p"]
    cfg = {task: {"category": "quality"} for task in tasks}
    for task in tasks:
        prediction = tmp_path / "predictions" / "full_cache" / f"{task}.jsonl"
        prediction.parent.mkdir(parents=True, exist_ok=True)
        prediction.write_text(json.dumps({"score": 1.0}) + "\n", encoding="utf-8")
    summarize(
        tmp_path, ["full_cache"], tasks, cfg,
        {"label": "Confirmatory six-task subset"},
    )
    scores = json.loads((tmp_path / "scores.json").read_text(encoding="utf-8"))
    macro = [row for row in scores["rows"] if row["category"] == "overall"]
    assert [row["scope"] for row in macro] == ["six_task_macro"]
    latex = (tmp_path / "scores.tex").read_text(encoding="utf-8")
    assert "Method & Macro" in latex
    assert "Eight-task macro" not in latex


def test_generation_kwargs_include_reliable_mask_and_greedy_defaults():
    import torch

    input_ids=torch.tensor([[1,2,3]])
    kwargs=deterministic_generation_kwargs(
        input_ids, eos_token_id=2, max_new_tokens=17,
    )
    assert torch.equal(kwargs["attention_mask"],torch.ones_like(input_ids))
    assert kwargs["do_sample"] is False
    assert kwargs["temperature"]==1.0
    assert kwargs["top_p"]==1.0
