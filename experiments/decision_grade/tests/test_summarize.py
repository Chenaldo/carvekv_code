import json

from experiments.decision_grade.summarize import run


def test_cross_resummarize_preserves_protocol_metadata(tmp_path):
    (tmp_path / "manifest.json").write_text(
        json.dumps({"protocol": {"preset": "time_bounded", "expected_records": 1,
                                 "layers": [0, 1]}}),
        encoding="utf-8",
    )
    (tmp_path / "samples.json").write_text(
        json.dumps([{"sample_id": "a"}]), encoding="utf-8",
    )
    record = {"sample_id": "a", "domain": "code", "layer_a": 0,
              "layer_b": 1, "spearman": .5, "jaccard": .4}
    (tmp_path / "raw.jsonl").write_text(json.dumps(record) + "\n", encoding="utf-8")
    run(tmp_path, seed=1)
    result = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert result["protocol"]["preset"] == "time_bounded"
    assert result["protocol"]["observed_valid_records"] == 1
    assert len(result["rows"]) == 2


def test_cross_resummarize_rejects_incomplete_grid(tmp_path):
    (tmp_path / "manifest.json").write_text(
        json.dumps({"protocol": {"preset": "time_bounded", "layers": [0, 1, 2]}}),
        encoding="utf-8",
    )
    (tmp_path / "samples.json").write_text(json.dumps([{"sample_id": "a"}]), encoding="utf-8")
    record = {"sample_id": "a", "domain": "code", "layer_a": 0,
              "layer_b": 1, "spearman": .5, "jaccard": .4}
    (tmp_path / "raw.jsonl").write_text(json.dumps(record) + "\n", encoding="utf-8")
    import pytest
    with pytest.raises(RuntimeError, match="incomplete"):
        run(tmp_path, seed=1)
