from experiments.decision_grade.datasets import deterministic_windows, middle_truncate

class Tok:
    def encode(self,text,add_special_tokens=False): return [ord(x)%31 for x in text]

def test_windows_are_seeded_and_have_ids():
    records=[{"text":"x"*30},{"text":"y"*30}]
    a=deterministic_windows(records,Tok(),text_field="text",domain="natural",window_size=10,min_tokens=10,count=3,seed=7)
    b=deterministic_windows(records,Tok(),text_field="text",domain="natural",window_size=10,min_tokens=10,count=3,seed=7)
    assert a==b and all(x["sample_id"].startswith("natural-") for x in a)

def test_middle_truncate_preserves_both_ends():
    assert middle_truncate(list(range(10)),5)==[0,1,7,8,9]

def test_partial_tail_is_not_a_paper_window():
    rows=deterministic_windows([{"text":"abcdef"}],Tok(),text_field="text",domain="natural",window_size=10,min_tokens=5,count=1,seed=1)
    assert rows==[]


def test_explicit_longbench_zip_never_contacts_hub(tmp_path, monkeypatch):
    import json
    import zipfile
    import huggingface_hub
    import pytest
    from experiments.decision_grade.datasets import load_longbench_records
    def forbidden(*args, **kwargs):
        pytest.fail("explicit local archive must not contact Hugging Face")
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", forbidden)
    archive = tmp_path / "data.zip"
    expected = [{"_id": "x", "context": "original", "input": "question", "answers": ["a"]}]
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("data/qasper.jsonl", json.dumps(expected[0]) + "\n")
    assert load_longbench_records("qasper", archive_path=archive) == expected
    with pytest.raises(ValueError, match="absent"):
        load_longbench_records("lcc", archive_path=archive)
    with pytest.raises(FileNotFoundError):
        load_longbench_records("qasper", archive_path=tmp_path / "missing.zip")
