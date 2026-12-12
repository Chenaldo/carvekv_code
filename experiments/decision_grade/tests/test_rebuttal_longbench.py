import pytest

from experiments.decision_grade.rebuttal_longbench import (
    select_samples, summarize, validate_records, check_identity,
)


class Tokenizer:
    def encode(self, text, add_special_tokens=True):
        return [int(x) for x in text.split()]


def test_long_selection_filters_actual_tokens_and_is_deterministic():
    rows = [{"_id": str(i), "context": " ".join(["1"] * (i + 1)),
             "input": "", "answers": ["yes"], "length": i + 1} for i in range(20)]
    config = {"qasper": {"prompt": "{context}", "max_gen": 3}}
    args = dict(records_by_task={"qasper": rows}, tokenizer=Tokenizer(),
                config=config, count=8, seed=7, contexts=[8, 12], min_tokens=12)
    first = select_samples(**args)
    assert first == select_samples(**args)
    assert len(first) == 8
    assert all(r["original_tokens"] >= 12 and len(r["token_ids"]) == 12 for r in first)
    assert [sum(r["stratum"] == s for r in first) for s in range(4)] == [2] * 4
    with pytest.raises(ValueError, match="requires"):
        select_samples(**{**args, "min_tokens": 30})


def test_source_subset_preserves_existing_strata():
    rows = [{"_id": str(i), "context": "1 2 3", "input": "", "answers": ["a"]}
            for i in range(16)]
    source = [{"task": "qasper", "_id": str(i), "stratum": i % 4} for i in range(16)]
    selected = select_samples({"qasper": rows}, Tokenizer(),
                              {"qasper": {"prompt": "{context}", "max_gen": 3}},
                              count=8, seed=7, contexts=[3], min_tokens=0, source=source)
    assert len(selected) == 8
    assert all(r["stratum"] == int(r["sample_id"]) % 4 for r in selected)


def test_incomplete_or_mismatched_budgets_are_not_complete():
    samples = [{"task": "qasper", "sample_id": "a"}]
    rows = [dict(task="qasper", sample_id="a", context=8, method=m,
                 score=s, physical_cache_bytes=b, runtime_seconds=1)
            for m, s, b in [("effective_support_routed", 10, 100), ("routed_rank_mean", 8, 100)]]
    methods = ["effective_support_routed", "routed_rank_mean"]
    assert validate_records(rows, samples, [8], methods)
    assert not validate_records(rows[:1], samples, [8], methods)
    result = summarize(rows, samples, [8], methods, bootstrap_samples=100)
    assert result["complete"]
    assert result["paired_deltas"][0]["delta_vs_routed"] == -2
    with pytest.raises(ValueError, match="bytes"):
        validate_records([rows[0], {**rows[1], "physical_cache_bytes": 101}], samples, [8], methods)
    with pytest.raises(ValueError, match="duplicate"):
        validate_records(rows + rows[:1], samples, [8], methods)


def test_resume_rejects_changed_source_or_protocol(tmp_path):
    path = tmp_path / "manifest.json"
    check_identity(path, {"model_sha": "a"})
    check_identity(path, {"model_sha": "a"})
    with pytest.raises(ValueError, match="different"):
        check_identity(path, {"model_sha": "b"})


def test_real_tiny_runner_can_resume_without_repeating_predictions(tmp_path, monkeypatch):
    import json
    from experiments.decision_grade import rebuttal_longbench as runner
    from configuration_deepseek import DeepseekV2Config
    from modeling_deepseek import DeepseekV2ForCausalLM
    config = DeepseekV2Config(vocab_size=32, hidden_size=16, intermediate_size=24,
                             num_hidden_layers=27, num_attention_heads=2,
                             kv_lora_rank=512, q_lora_rank=8, qk_rope_head_dim=4,
                             qk_nope_head_dim=4, v_head_dim=4, n_routed_experts=None,
                             max_position_embeddings=128, bos_token_id=0, eos_token_id=31, pad_token_id=0)
    config.rope_scaling = None
    config._attn_implementation = "eager"
    model = DeepseekV2ForCausalLM(config).eval()
    class TinyTokenizer:
        eos_token_id = 31
        def decode(self, ids, skip_special_tokens=True):
            return "yes"
    monkeypatch.setattr(runner, "load_local_model", lambda *a, **kw: (model, TinyTokenizer()))
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    for filename in ("tokenizer.json", "tokenizer_config.json", "config.json", "model.safetensors.index.json"):
        (model_dir / filename).write_text("{}", encoding="utf8")
    samples = [dict(task="qasper", sample_id="a", original_tokens=64,
                    token_ids=[1, 2] * 32, answers=["yes"], max_new_tokens=3, stratum=0)]
    frozen = dict(samples=samples, samples_sha=runner.digest(samples),
                  identity=dict(contexts=[64], tokenizer=runner.tokenizer_identity(model_dir)))
    path = tmp_path / "samples.json"
    path.write_text(json.dumps(frozen), encoding="utf8")
    args = runner.build_parser().parse_args([
        "run", "--model-path", str(model_dir), "--samples-json", str(path),
        "--output-dir", str(tmp_path / "out"), "--device", "cpu", "--dtype", "fp32",
        "--score-queries", "8", "--methods", "full_cache", "effective_support_routed",
        "routed_no_pooling", "--max-new-records", "1"])
    assert runner.run(args) == 0
    args.max_new_records = 0
    assert runner.run(args) == 0
    rows = [json.loads(l) for l in (tmp_path / "out" / "predictions.jsonl").read_text().splitlines()]
    assert len(rows) == 3
    assert rows[1]["physical_cache_bytes"] == rows[2]["physical_cache_bytes"]
    monkeypatch.setattr(runner, "load_local_model", lambda *a, **kw: pytest.fail("completed run reloaded model"))
    assert runner.run(args) == 0
