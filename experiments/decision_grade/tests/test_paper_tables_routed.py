import math
import re
from types import SimpleNamespace

import pytest
import experiments.paper_tables_routed as paper_tables_routed

from experiments.paper_tables_routed import (
    NIAH_KEY_FIELDS,
    PAPER_PROTOCOL,
    _adaptive_physical_bounds,
    _niah_baseline_calibration,
    _require_niah_baseline_calibration,
    _routed_micro_kernel,
    _summarize_niah_rows,
    _table2_physical_retention_window,
    configure_paper_variant,
    configure_table2_variant,
    configure_table4_variant,
    mean_window_perplexity,
    summarize_table4_ppl,
)


def test_table2_one_step_decode_metric_accepts_new_and_legacy_records():
    assert hasattr(paper_tables_routed, "_table2_one_step_decode_ms")
    decode_ms = paper_tables_routed._table2_one_step_decode_ms
    assert decode_ms({"one_step_decode_ms": 12.5}) == 12.5
    assert decode_ms({"ttft_ms": 12.5}) == 12.5


class FakeModel:
    def __init__(self, layers=27):
        self.model = SimpleNamespace(
            layers=[SimpleNamespace(self_attn=SimpleNamespace()) for _ in range(layers)]
        )
        self.calls = []

    def configure_eviction_experiment(self, **kwargs):
        self.calls.append(kwargs)


def test_paper_protocol_matches_current_tables():
    assert PAPER_PROTOCOL["table2"] == {
        "contexts": [4096, 8192, 16384, 32768, 65536],
        "variants": ["baseline", "c70", "c60"],
        "physical_retention_schedule": {
            "base_context": 4096,
            "global_min": 0.50,
            "global_max": 0.70,
            "window_width": 0.04,
            "decay_per_doubling": 0.03,
            "upper_at_base": {
                "c60": 0.65,
                "c70": 0.70,
            },
        },
        "measurements_per_cell": 1,
    }
    assert PAPER_PROTOCOL["table3"]["suffix"] == {
        "windows": 20,
        "prefix_length": 4096,
        "suffix_length": 512,
        "stride": 512,
        "aggregation": "mean_window_ppl",
    }
    assert PAPER_PROTOCOL["table3"]["niah"] == {
        "protocol_version": "calibrated_paired_v1",
        "contexts": [4096, 8192],
        "depths": [0.10, 0.30, 0.50, 0.70, 0.90],
        "needles": [
            73847,
            51293,
            88421,
            62017,
            39584,
            14729,
            96351,
            42683,
            57109,
            80933,
            25461,
            69713,
            34187,
            77539,
            91847,
            48329,
            15673,
            86741,
            23059,
            64927,
        ],
        "distractors": 6,
        "hard_filler": False,
        "confusable_decoys": True,
        "baseline_min_recall": 0.90,
    }
    assert PAPER_PROTOCOL["table4"]["suffix"]["windows"] == 50
    assert PAPER_PROTOCOL["table4"]["suffix"]["retained_ratio"] == pytest.approx(0.70)
    assert PAPER_PROTOCOL["table4"]["suffix"]["variants"] == [
        "baseline",
        "carvekv",
        "streamingllm",
        "snapkv_mla_adapted",
    ]
    assert PAPER_PROTOCOL["table4"]["microbenchmark"] == {
        "contexts": [2048, 4096, 8192],
        "retained_ratio": 0.50,
        "warmups": 3,
        "repeats": 10,
        "dtype": "fp16",
    }


@pytest.mark.parametrize(
    "variant,floor,pool,score_layers,decision,min_keep,max_keep",
    [
        ("c90", 0.90, 4, [4, 6, 8, 12, 16], 16, 0.30, 0.98),
        ("c85", 0.85, 4, [4, 6, 8, 12, 16], 16, 0.30, 0.98),
        ("hd_c90", 0.90, 0, [4, 6, 8, 12, 16], 16, 0.30, 0.98),
        ("fixed_ratio_70", 0.90, 4, [4, 6, 8, 12, 16], 16, 0.70, 0.70),
        ("single_L6", 0.90, 4, [6], 16, 0.30, 0.98),
        ("single_L12", 0.90, 4, [12], 16, 0.30, 0.98),
    ],
)
def test_configure_paper_variant_changes_only_intended_ablation_axis(
    variant, floor, pool, score_layers, decision, min_keep, max_keep
):
    model = FakeModel()
    metadata = configure_paper_variant(model, variant, score_queries=512)

    assert model.calls[-1] == {
        "enabled": True,
        "method": "effective_support_routed",
        "target_cache_size": None,
        "score_queries": 512,
    }
    for layer in model.model.layers:
        attn = layer.self_attn
        assert attn.latent_eviction_coverage_floor == pytest.approx(floor)
        assert attn.latent_eviction_pool_ratio == pool
        assert attn.latent_eviction_score_layers == score_layers
        assert attn.latent_eviction_decision_layer == decision
        assert attn.latent_eviction_min_keep == pytest.approx(min_keep)
        assert attn.latent_eviction_max_keep == pytest.approx(max_keep)
        assert attn.latent_eviction_effective_support_router is True
    assert metadata["paper_variant"] == variant


def test_fixed_budget_carvekv_uses_final_router_and_exact_physical_target():
    model = FakeModel()
    metadata = configure_paper_variant(
        model, "carvekv_fixed", target_cache_size=2867, score_queries=512
    )
    assert model.calls[-1]["method"] == "effective_support_routed"
    assert model.calls[-1]["target_cache_size"] == 2867
    assert metadata["adaptive_budget"] is False
    assert metadata["physical_target_entries"] == 2867


@pytest.mark.parametrize("context", [4096, 8192, 16384, 32768, 65536])
def test_adaptive_physical_bounds_map_exactly_to_50_and_70_percent(context):
    bounds = _adaptive_physical_bounds(
        context,
        min_physical_ratio=0.50,
        max_physical_ratio=0.70,
        protected=20,
        pool_ratio=4,
    )
    assert bounds["min_physical_entries"] == round(context * 0.50)
    assert bounds["max_physical_entries"] == round(context * 0.70)
    assert 0.0 < bounds["min_mid_keep_ratio"] < bounds["max_mid_keep_ratio"] < 1.0


@pytest.mark.parametrize(
    "variant,expected",
    [
        (
            "c70",
            [
                (0.66, 0.70),
                (0.63, 0.67),
                (0.60, 0.64),
                (0.57, 0.61),
                (0.54, 0.58),
            ],
        ),
        (
            "c60",
            [
                (0.61, 0.65),
                (0.58, 0.62),
                (0.55, 0.59),
                (0.52, 0.56),
                (0.50, 0.53),
            ],
        ),
    ],
)
def test_table2_physical_retention_window_changes_with_context(variant, expected):
    contexts = PAPER_PROTOCOL["table2"]["contexts"]
    actual = [
        _table2_physical_retention_window(context, variant)
        for context in contexts
    ]

    assert actual == pytest.approx(expected)
    assert len(set(actual)) == len(contexts)
    assert all(0.50 <= lower < upper <= 0.70 for lower, upper in actual)


@pytest.mark.parametrize(
    "variant,floor,min_entries,max_entries",
    [
        ("c60", 0.60, 2499, 2662),
        ("c70", 0.70, 2703, 2867),
    ],
)
def test_table2_variants_remain_adaptive_with_distinct_physical_bounds(
    variant, floor, min_entries, max_entries
):
    model = FakeModel()
    metadata = configure_table2_variant(
        model,
        variant,
        context=4096,
        score_queries=512,
    )

    assert model.calls[-1]["target_cache_size"] is None
    assert metadata["adaptive_budget"] is True
    assert metadata["coverage_floor"] == pytest.approx(floor)
    assert metadata["min_physical_entries"] == min_entries
    assert metadata["max_physical_entries"] == max_entries
    for layer in model.model.layers:
        assert layer.self_attn.latent_eviction_min_keep == pytest.approx(
            metadata["min_mid_keep_ratio"]
        )
        assert layer.self_attn.latent_eviction_max_keep == pytest.approx(
            metadata["max_mid_keep_ratio"]
        )


def test_table2_c60_and_c70_do_not_share_the_same_adaptive_ceiling():
    c60 = configure_table2_variant(FakeModel(), "c60", context=8192)
    c70 = configure_table2_variant(FakeModel(), "c70", context=8192)

    assert c60["max_physical_entries"] == round(8192 * 0.62)
    assert c70["max_physical_entries"] == round(8192 * 0.67)
    assert c60["max_mid_keep_ratio"] < c70["max_mid_keep_ratio"]


def test_calibrated_niah_prompt_is_deterministic_and_exact_length():
    torch = pytest.importorskip("torch")
    from comprehensive_evaluation import _build_niah_prompt

    class CharacterTokenizer:
        eos_token_id = 0

        def __call__(self, text, return_tensors="pt", truncation=False, max_length=None):
            values = [ord(char) for char in text]
            if truncation and max_length is not None:
                values = values[:max_length]
            return SimpleNamespace(input_ids=torch.tensor([values], dtype=torch.long))

        def decode(self, token_ids, skip_special_tokens=True):
            return "".join(chr(int(value)) for value in token_ids)

    tokenizer = CharacterTokenizer()
    prompt_ids, expected = _build_niah_prompt(
        tokenizer,
        target_len=4096,
        needle_val=73847,
        depth=0.5,
        device=torch.device("cpu"),
        n_decoys=6,
        hard_filler=False,
        confusable_decoys=True,
    )
    repeated_ids, repeated_expected = _build_niah_prompt(
        tokenizer,
        target_len=4096,
        needle_val=73847,
        depth=0.5,
        device=torch.device("cpu"),
        n_decoys=6,
        hard_filler=False,
        confusable_decoys=True,
    )
    prompt = tokenizer.decode(prompt_ids[0])

    assert expected == "73847"
    assert repeated_expected == expected
    assert torch.equal(repeated_ids, prompt_ids)
    assert prompt_ids.shape == (1, 4096)
    assert prompt.count("\nREAL_ANSWER = 73847\n") == 1
    assert prompt.count("# RETRIEVAL RECORD") == 7
    assert len(re.findall(r"REAL_ANSWER_BACKUP_\d+ = \d{5}", prompt)) == 6
    assert "not any REAL_ANSWER_BACKUP variable" in prompt

    values = re.findall(r"REAL_ANSWER(?:_BACKUP_\d+)? = (\d{5})", prompt)
    assert len(values) == 7
    assert len(set(values)) == 7


def test_niah_answer_details_keep_generated_text_and_first_digit_run():
    from comprehensive_evaluation import _extract_niah_prediction

    details = _extract_niah_prediction("  73847\nextra 12345", "73847")

    assert details == {
        "generated_answer": "  73847\nextra 12345",
        "predicted_digits": "73847",
        "hit": True,
    }


def test_niah_summary_reports_raw_conditional_and_paired_metrics():
    version = "calibrated_paired_v1"
    rows = [
        {"variant": "baseline", "context": 4096, "depth": 0.1, "needle": 11111, "protocol_version": version, "hit": True},
        {"variant": "baseline", "context": 4096, "depth": 0.5, "needle": 22222, "protocol_version": version, "hit": False},
        {"variant": "baseline", "context": 4096, "depth": 0.9, "needle": 33333, "protocol_version": version, "hit": True},
        {"variant": "c90", "context": 4096, "depth": 0.1, "needle": 11111, "protocol_version": version, "hit": True},
        {"variant": "c90", "context": 4096, "depth": 0.5, "needle": 22222, "protocol_version": version, "hit": True},
        {"variant": "c90", "context": 4096, "depth": 0.9, "needle": 33333, "protocol_version": version, "hit": False},
    ]

    summary = _summarize_niah_rows(
        rows,
        variants=["baseline", "c90"],
        contexts=[4096],
        protocol_version=version,
    )

    baseline, c90 = summary
    assert baseline["niah_4096_recall"] == pytest.approx(2 / 3)
    assert baseline["niah_4096_baseline_conditioned_recall"] == pytest.approx(1.0)
    assert baseline["niah_4096_delta_vs_baseline"] == pytest.approx(0.0)
    assert c90["niah_4096_recall"] == pytest.approx(2 / 3)
    assert c90["niah_4096_baseline_conditioned_recall"] == pytest.approx(0.5)
    assert c90["niah_4096_baseline_conditioned_correct"] == 1
    assert c90["niah_4096_baseline_conditioned_total"] == 2
    assert c90["niah_4096_delta_vs_baseline"] == pytest.approx(0.0)


def test_niah_baseline_calibration_fails_below_threshold():
    version = "calibrated_paired_v1"
    rows = [
        {"variant": "baseline", "context": 4096, "depth": 0.1, "needle": i, "protocol_version": version, "hit": i < 8}
        for i in range(10)
    ]

    calibration = _niah_baseline_calibration(
        rows,
        contexts=[4096],
        protocol_version=version,
        min_recall=0.90,
    )

    assert calibration["passed"] is False
    assert calibration["contexts"] == [
        {"context": 4096, "correct": 8, "total": 10, "recall": 0.8, "passed": False}
    ]

    with pytest.raises(RuntimeError, match="below 90%"):
        _require_niah_baseline_calibration(calibration)


def test_niah_resume_identity_is_versioned_and_baseline_runs_first():
    assert NIAH_KEY_FIELDS == (
        "protocol_version",
        "variant",
        "context",
        "depth",
        "needle",
    )
    assert PAPER_PROTOCOL["table3"]["variants"][0] == "baseline"


def test_baseline_disables_eviction():
    model = FakeModel()
    configure_paper_variant(model, "baseline", score_queries=512)
    assert model.calls[-1]["enabled"] is False
    assert model.calls[-1]["method"] == "full_cache"


@pytest.mark.parametrize(
    "variant,method",
    [
        ("carvekv", "effective_support_routed"),
        ("streamingllm", "streamingllm"),
        ("snapkv_mla_adapted", "snapkv_mla_adapted"),
    ],
)
def test_table4_variants_use_the_same_fixed_physical_budget(variant, method):
    model = FakeModel()
    metadata = configure_table4_variant(
        model,
        variant,
        target_cache_size=2867,
        score_queries=512,
    )
    assert model.calls[-1] == {
        "enabled": True,
        "method": method,
        "target_cache_size": 2867,
        "score_queries": 512,
    }
    assert metadata["paper_variant"] == variant
    assert metadata["physical_target_entries"] == 2867


def test_table4_summary_reports_all_methods_against_same_run_baseline():
    rows = []
    ppls = {
        "baseline": (2.0, 4.0),
        "carvekv": (2.2, 4.4),
        "streamingllm": (2.4, 4.8),
        "snapkv_mla_adapted": (2.6, 5.2),
    }
    for window_id in ("w0", "w1"):
        for variant, (first, second) in ppls.items():
            ppl = first if window_id == "w0" else second
            rows.append(
                {
                    "window_id": window_id,
                    "variant": variant,
                    "nll_sum": math.log(ppl),
                    "scored_tokens": 1,
                }
            )

    summary = summarize_table4_ppl(
        rows,
        window_ids=["w0", "w1"],
        variants=PAPER_PROTOCOL["table4"]["suffix"]["variants"],
        retained_ratio=0.70,
    )

    assert summary["baseline_ppl"] == pytest.approx(3.0)
    assert [row["variant"] for row in summary["results"]] == list(ppls)
    assert summary["results"][1]["ppl"] == pytest.approx(3.3)
    assert summary["results"][1]["delta_ppl"] == pytest.approx(0.3)
    assert summary["results"][3]["display_name"] == "SnapKV-style MLA adapted"


def test_mean_window_ppl_uses_window_mean_not_corpus_nll():
    rows = [
        {"nll_sum": 0.0, "scored_tokens": 1},
        {"nll_sum": 2.0, "scored_tokens": 2},
    ]
    assert mean_window_perplexity(rows) == pytest.approx((1.0 + math.e) / 2.0)


def test_routed_micro_kernel_hits_exact_physical_budget():
    torch = pytest.importorskip("torch")
    torch.manual_seed(7)
    context = 64
    result_c, result_kpe = _routed_micro_kernel(
        c_kv=torch.randn(1, context, 512),
        q_abs=torch.randn(1, 16, context, 512),
        q_pe=torch.randn(1, 16, context, 64),
        k_pe=torch.randn(1, 1, context, 64),
        w_uv=torch.randn(16, 128, 512).mul_(0.02),
        target=32,
        score_queries=8,
    )
    assert result_c.shape == (1, 32, 512)
    assert result_kpe.shape == (1, 1, 32, 64)


def test_lazy_causal_mask_materializes_only_requested_query_rows():
    torch = pytest.importorskip("torch")
    mask_type = getattr(paper_tables_routed, "_LazyCausalMask", None)
    assert mask_type is not None, "long-prefill lazy causal mask is not implemented"
    mask = mask_type(
        batch_size=1,
        query_length=8,
        key_length=8,
        past_key_values_length=0,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    assert mask.size() == (1, 1, 8, 8)
    chunk = mask[:, :, 2:5]
    assert chunk.shape == (1, 1, 3, 8)
    blocked = torch.finfo(torch.float32).min
    expected = torch.tensor(
        [
            [0.0, 0.0, 0.0, blocked, blocked, blocked, blocked, blocked],
            [0.0, 0.0, 0.0, 0.0, blocked, blocked, blocked, blocked],
            [0.0, 0.0, 0.0, 0.0, 0.0, blocked, blocked, blocked],
        ]
    ).view(1, 1, 3, 8)
    assert torch.equal(chunk, expected)


def test_lazy_causal_mask_accounts_for_existing_cache_positions():
    torch = pytest.importorskip("torch")
    mask_type = getattr(paper_tables_routed, "_LazyCausalMask", None)
    assert mask_type is not None, "long-prefill lazy causal mask is not implemented"
    mask = mask_type(
        batch_size=1,
        query_length=2,
        key_length=6,
        past_key_values_length=4,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    chunk = mask[:, :, :]
    blocked = torch.finfo(torch.float32).min
    assert chunk[0, 0, 0].tolist() == [0.0, 0.0, 0.0, 0.0, 0.0, blocked]
    assert chunk[0, 0, 1].tolist() == [0.0] * 6
