import json

import pytest

from experiments.decision_grade.datasets import (
    resolve_longbench_manifest,
    stratified_longbench_sample,
)


def records(n=25):
    return [{"_id": f"id-{i:02d}", "length": (i * 17) % 101,
             "context": "x", "input": "q", "answers": ["a"]}
            for i in range(n)]


def test_sixteen_samples_are_balanced_across_four_rank_strata():
    chosen, manifest = stratified_longbench_sample(records(), count=16, seed=7)
    assert len(chosen) == len(manifest) == 16
    assert {str(row["stratum"]): 0 for row in manifest}.keys() == {"0", "1", "2", "3"}
    assert [sum(row["stratum"] == s for row in manifest) for s in range(4)] == [4, 4, 4, 4]
    assert len({row["_id"] for row in manifest}) == 16
    assert [row["_id"] for row in manifest] == sorted(row["_id"] for row in manifest)


def test_ten_samples_are_distributed_as_evenly_as_possible():
    chosen, manifest = stratified_longbench_sample(records(), count=10, seed=7)
    assert len(chosen) == len(manifest) == 10
    assert [sum(row["stratum"] == s for row in manifest) for s in range(4)] == [3, 3, 2, 2]


def test_sampling_is_deterministic_and_seed_sensitive():
    _, first = stratified_longbench_sample(records(), count=16, seed=7)
    _, again = stratified_longbench_sample(records(), count=16, seed=7)
    _, other = stratified_longbench_sample(records(), count=16, seed=8)
    assert first == again
    assert first != other


def test_too_few_records_are_rejected():
    with pytest.raises(ValueError, match="requires 16"):
        stratified_longbench_sample(records(15), count=16, seed=7)


def test_manifest_is_created_and_verified_on_resume(tmp_path):
    path = tmp_path / "longbench_samples.json"
    source = {"qasper": records()}
    selected, manifest = resolve_longbench_manifest(
        source, path, count=16, seed=9, resume=True,
    )
    assert path.exists() and len(selected["qasper"]) == 16
    assert json.loads(path.read_text(encoding="utf-8")) == manifest
    selected_again, manifest_again = resolve_longbench_manifest(
        source, path, count=16, seed=999, resume=True,
    )
    assert manifest_again == manifest
    assert [r["_id"] for r in selected_again["qasper"]] == [r["_id"] for r in selected["qasper"]]


def test_ten_sample_manifest_is_verified_on_resume(tmp_path):
    path = tmp_path / "longbench_samples.json"
    source = {"qasper": records()}
    _, manifest = resolve_longbench_manifest(
        source, path, count=10, seed=9, resume=True,
    )
    assert [sum(row["stratum"] == s for row in manifest["samples"])
            for s in range(4)] == [3, 3, 2, 2]
    _, resumed = resolve_longbench_manifest(
        source, path, count=10, seed=999, resume=True,
    )
    assert resumed == manifest


def test_resume_rejects_changed_official_length(tmp_path):
    path = tmp_path / "longbench_samples.json"
    source = {"qasper": records()}
    resolve_longbench_manifest(source, path, count=16, seed=9, resume=True)
    changed = records()
    saved_id = json.loads(path.read_text(encoding="utf-8"))["samples"][0]["_id"]
    next(row for row in changed if row["_id"] == saved_id)["length"] += 1
    with pytest.raises(ValueError, match="length changed"):
        resolve_longbench_manifest({"qasper": changed}, path, count=16, seed=9, resume=True)


def test_resume_rejects_unbalanced_saved_strata(tmp_path):
    path = tmp_path / "longbench_samples.json"
    source = {"qasper": records()}
    resolve_longbench_manifest(source, path, count=16, seed=9, resume=True)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["samples"][0]["stratum"] = 1
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="strata"):
        resolve_longbench_manifest(source, path, count=16, seed=9, resume=True)


def test_complete_splits_are_not_labeled_as_stratified(tmp_path):
    _, manifest = resolve_longbench_manifest(
        {"qasper": records(3)}, tmp_path / "samples.json",
        count=None, seed=9, resume=True,
    )
    assert manifest["selection"] == "complete_task_splits"
