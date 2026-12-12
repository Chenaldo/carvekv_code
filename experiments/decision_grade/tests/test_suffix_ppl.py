import math
from types import SimpleNamespace

import pytest
import torch

from experiments.decision_grade.datasets import deterministic_suffix_windows
from experiments.decision_grade.protocols import resolve_protocol
from experiments.decision_grade.statistics import paired_bootstrap_mean_ci
from experiments.decision_grade.suffix_ppl_matched_budget import (
    build_suffix_forward_inputs,
    corpus_perplexity,
    evaluate_window,
    suffix_nll,
    validate_complete_grid,
)


class IntegerTokenizer:
    name_or_path = "integer-tokenizer"

    def encode(self, text, add_special_tokens=False):
        del add_special_tokens
        return [int(value) for value in text.split()]


def test_review_scale_suffix_ppl_protocol_is_canonical():
    protocol = resolve_protocol("suffix_ppl", review_scale=True)
    assert protocol.windows == 100
    assert protocol.prefix_length == 4096
    assert protocol.suffix_length == 512
    assert protocol.stride == 512
    assert protocol.retained_ratio == pytest.approx(0.60)
    assert protocol.expected_records == 600
    assert protocol.methods == (
        "full_cache", "carvekv", "hard_eviction", "single_l6", "single_l12",
        "snapkv_mla_adapted",
    )


def test_suffix_forward_inputs_use_logical_positions_and_physical_mask():
    position_ids, attention_mask = build_suffix_forward_inputs(
        physical_past_length=100,
        logical_prefix_length=4096,
        suffix_length=512,
        device="cpu",
    )
    assert position_ids.shape == (1, 512)
    assert position_ids[0, 0].item() == 4096
    assert position_ids[0, -1].item() == 4607
    assert attention_mask.shape == (1, 612)
    assert torch.equal(attention_mask, torch.ones_like(attention_mask))


def test_corpus_perplexity_aggregates_token_weighted_nll():
    rows = [
        {"nll_sum": math.log(2.0) * 10, "scored_tokens": 10},
        {"nll_sum": math.log(8.0) * 30, "scored_tokens": 30},
    ]
    assert corpus_perplexity(rows) == pytest.approx(2.0 ** 0.25 * 8.0 ** 0.75)


def test_suffix_nll_scores_the_first_suffix_token_from_prefix_logits():
    # Prefix predicts token 0 perfectly; suffix positions predict tokens 1 and 2.
    prefix_last_logits = torch.tensor([[10.0, 0.0, 0.0]])
    suffix_logits = torch.tensor([[[0.0, 10.0, 0.0], [0.0, 0.0, 10.0], [1.0, 1.0, 1.0]]])
    suffix_ids = torch.tensor([[0, 1, 2]])
    nll_sum, scored_tokens = suffix_nll(prefix_last_logits, suffix_logits, suffix_ids)
    assert scored_tokens == 3
    assert nll_sum < 0.001


def test_paired_bootstrap_is_paired_and_deterministic():
    result_a = paired_bootstrap_mean_ci([1.0, 2.0, 4.0], [0.5, 1.5, 3.5], seed=7, n_resamples=500)
    result_b = paired_bootstrap_mean_ci([1.0, 2.0, 4.0], [0.5, 1.5, 3.5], seed=7, n_resamples=500)
    assert result_a == result_b
    assert result_a[0] == pytest.approx(0.5)
    assert result_a[1:] == pytest.approx((0.5, 0.5))
    with pytest.raises(ValueError, match="same length"):
        paired_bootstrap_mean_ci([1.0], [1.0, 2.0], seed=7)


def test_grid_validation_rejects_missing_and_duplicate_cells():
    rows = [
        {"window_id": window_id, "method": method}
        for window_id in ("a", "b") for method in ("full_cache", "carvekv")
    ]
    assert validate_complete_grid(rows, ("a", "b"), ("full_cache", "carvekv")) == 4
    with pytest.raises(RuntimeError, match="incomplete"):
        validate_complete_grid(rows[:-1], ("a", "b"), ("full_cache", "carvekv"))
    with pytest.raises(RuntimeError, match="duplicate"):
        validate_complete_grid(rows + [rows[0]], ("a", "b"), ("full_cache", "carvekv"))


def test_deterministic_suffix_windows_have_exact_lengths_and_stable_ids():
    records = [{"whole_func_string": " ".join(str(i) for i in range(40))}]
    kwargs = dict(
        tokenizer=IntegerTokenizer(), text_field="whole_func_string", domain="code",
        count=3, prefix_length=8, suffix_length=4, stride=4,
    )
    first = deterministic_suffix_windows(records, **kwargs)
    second = deterministic_suffix_windows(records, **kwargs)
    assert first == second
    assert len({row["window_id"] for row in first}) == 3
    assert [row["offset"] for row in first] == [0, 4, 8]
    assert all(len(row["prefix_ids"]) == 8 for row in first)
    assert all(len(row["suffix_ids"]) == 4 for row in first)


class FakeCore:
    def __init__(self, owner):
        self.owner = owner
        self.calls = []

    def __call__(self, *, input_ids, past_key_values, attention_mask=None,
                 position_ids=None, use_cache=True, return_dict=True):
        del return_dict
        self.calls.append({
            "input_ids": input_ids.detach().clone(),
            "attention_mask": None if attention_mask is None else attention_mask.detach().clone(),
            "position_ids": None if position_ids is None else position_ids.detach().clone(),
            "use_cache": use_cache,
        })
        if len(self.calls) == 1:
            physical = input_ids.shape[1] if self.owner.target is None else self.owner.target
            keys = torch.zeros(1, 1, physical, 2)
            values = torch.zeros(1, 1, physical, 2)
            past_key_values.update(keys, values, 0)
        hidden = torch.zeros(1, input_ids.shape[1], 3)
        for index, token in enumerate(input_ids[0].tolist()):
            hidden[0, index, token % 3] = 10.0
        return SimpleNamespace(last_hidden_state=hidden, past_key_values=past_key_values)


class FakeModel:
    def __init__(self):
        self.target = None
        self.model = FakeCore(self)
        self.lm_head = lambda hidden: hidden

    def configure_eviction_experiment(self, **kwargs):
        self.target = kwargs["target_cache_size"]

    def get_last_eviction_stats(self):
        physical = self.model.calls[0]["input_ids"].shape[1] if self.target is None else self.target
        return {"final_cache_lengths": [physical]}

    def clear_eviction_experiment_state(self):
        pass


def test_evaluate_window_uses_physical_mask_and_absolute_suffix_positions():
    model = FakeModel()
    row = evaluate_window(
        model=model,
        window={"window_id": "w0", "prefix_ids": [0, 1, 2, 0], "suffix_ids": [0, 1, 2]},
        method="hard_eviction",
        retained_ratio=0.5,
        score_queries=2,
        device="cpu",
        protected_tokens=0,
    )
    assert row["logical_prefix_tokens"] == 4
    assert row["logical_suffix_tokens"] == 3
    assert row["physical_cache_tokens"] == 2
    assert row["scored_tokens"] == 3
    suffix_call = model.model.calls[1]
    assert suffix_call["position_ids"].tolist() == [[4, 5, 6]]
    assert suffix_call["attention_mask"].shape == (1, 5)
