import json
import time

import pytest

from experiments.decision_grade.common import (
    JsonlStore, RuntimeTracker, align_tokenizer_context_limit,
    atomic_write_json, failure_counts,
    set_hf_endpoint, write_or_validate_manifest,
)


def test_jsonl_store_skips_existing_record(tmp_path):
    store = JsonlStore(tmp_path / "raw.jsonl", key_fields=("sample", "method"))
    assert store.append({"sample": "a", "method": "full", "value": 1})
    assert not store.append({"sample": "a", "method": "full", "value": 2})
    rows = (tmp_path / "raw.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(rows) == 1
    assert json.loads(rows[0])["value"] == 1


def test_jsonl_store_resumes_existing_file(tmp_path):
    path = tmp_path / "raw.jsonl"
    path.write_text('{"sample":"a","method":"full"}\n', encoding="utf-8")
    store = JsonlStore(path, key_fields=("sample", "method"))
    assert store.contains({"sample": "a", "method": "full"})
    assert store.append({"sample": "b", "method": "full"})


def test_jsonl_store_requires_key_fields(tmp_path):
    store = JsonlStore(tmp_path / "raw.jsonl", key_fields=("sample", "method"))
    with pytest.raises(KeyError, match="method"):
        store.append({"sample": "a"})


def test_no_resume_refuses_existing_checkpoint(tmp_path):
    path = tmp_path / "raw.jsonl"
    path.write_text('{"sample":"a"}\n', encoding="utf-8")
    with pytest.raises(FileExistsError):
        JsonlStore(path, key_fields=("sample",), resume=False)


def test_atomic_write_json_replaces_complete_document(tmp_path):
    path = tmp_path / "summary.json"
    atomic_write_json(path, {"status": "complete", "count": 3})
    assert json.loads(path.read_text(encoding="utf-8")) == {
        "status": "complete", "count": 3,
    }


def test_set_hf_endpoint_updates_environment(monkeypatch):
    monkeypatch.delenv("HF_ENDPOINT", raising=False)
    endpoint = set_hf_endpoint("https://hf-mirror.example")
    assert endpoint == "https://hf-mirror.example"
    import os
    assert os.environ["HF_ENDPOINT"] == endpoint


def test_resume_rejects_changed_resolved_protocol(tmp_path):
    path=tmp_path/"manifest.json"
    atomic_write_json(path,{"parameters":{"seed":1},"protocol":{"preset":"time_bounded","expected_records":10}})
    with pytest.raises(ValueError,match="protocol"):
        write_or_validate_manifest(path,{"parameters":{"seed":1},"protocol":{"preset":"time_bounded","expected_records":12}},resume=True)


def test_resume_accepts_same_protocol_after_json_converts_tuples_to_lists(tmp_path):
    path=tmp_path/"manifest.json"
    manifest={
        "parameters":{"seed":2027},
        "protocol":{
            "preset":"time_bounded",
            "tasks":("qasper","hotpotqa"),
            "methods":("full_cache","carvekv"),
        },
    }
    write_or_validate_manifest(path,manifest,resume=True)
    write_or_validate_manifest(path,manifest,resume=True)


def test_runtime_tracker_preserves_accumulated_elapsed_on_resume(tmp_path):
    path=tmp_path/"runtime.json"
    atomic_write_json(path,{"preset":"time_bounded","run_started_at":"old","elapsed_wall_seconds":100,"completed_records":5,"expected_records":10})
    tracker=RuntimeTracker(path,preset="time_bounded",expected=10,initial_completed=5)
    result=tracker.update(5,finished=True)
    assert result["elapsed_wall_seconds"]>=100
    assert result["run_started_at"]=="old"


def test_runtime_tracker_can_include_preparation_time(tmp_path):
    tracker=RuntimeTracker(tmp_path/"runtime.json",preset="time_bounded",expected=10,
                           session_started_monotonic=time.perf_counter()-5)
    assert tracker.update(1)["elapsed_wall_seconds"]>=5


def test_failure_counts_separate_resolved_history_from_unresolved_keys(tmp_path):
    path=tmp_path/"failures.jsonl"
    path.write_text(
        "\n".join((
            '{"task":"qasper","sample_id":"a","method":"full_cache"}',
            '{"task":"qasper","sample_id":"a","method":"full_cache"}',
            '{"task":"qasper","sample_id":"b","method":"carvekv"}',
        ))+"\n",
        encoding="utf-8",
    )
    result=failure_counts(
        path,
        key_fields=("task","sample_id","method"),
        successful_keys={("qasper","a","full_cache")},
    )
    assert result=={"historical_failure_count":3,"failure_count":1}


def test_tokenizer_warning_limit_is_aligned_to_model_context():
    from types import SimpleNamespace

    tokenizer=SimpleNamespace(model_max_length=16384)
    config=SimpleNamespace(max_position_embeddings=163840)
    align_tokenizer_context_limit(tokenizer,config)
    assert tokenizer.model_max_length==163840
