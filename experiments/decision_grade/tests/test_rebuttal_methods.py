import pytest
import torch
from transformers.cache_utils import DynamicCache

from configuration_deepseek import DeepseekV2Config
from modeling_deepseek import DeepseekV2ForCausalLM
from experiments.decision_grade.model_adapter import configure_method


METHODS = (
    "routed_global_only", "routed_tail_only", "routed_fixed_quota",
    "routed_rank_mean", "routed_single_l16", "routed_no_pooling",
    "snapkv_mla_smoothed",
)


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(42)
    config = DeepseekV2Config(
        vocab_size=32, hidden_size=16, intermediate_size=24,
        moe_intermediate_size=8, num_hidden_layers=17, num_attention_heads=2,
        kv_lora_rank=8, q_lora_rank=8, qk_rope_head_dim=4,
        qk_nope_head_dim=4, v_head_dim=4, n_routed_experts=None,
        max_position_embeddings=128, attention_dropout=0.0, rope_scaling=None,
        bos_token_id=0, eos_token_id=31, pad_token_id=0,
    )
    config._attn_implementation = "eager"
    config.rope_scaling = None
    return DeepseekV2ForCausalLM(config).eval()


@pytest.mark.parametrize("method", METHODS)
def test_real_prefill_and_decode_have_exact_budget(model, method):
    configure_method(model, method, 38, score_queries=8)
    attn = model.model.layers[16].self_attn
    assert attn.latent_eviction_decision_layer == 16
    if method == "routed_single_l16":
        assert attn.latent_eviction_score_layers == [16]
    if method == "routed_rank_mean":
        assert attn.latent_eviction_committee_aggregation == "rank_mean"
    cache = DynamicCache()
    with torch.inference_mode():
        pre = model(torch.arange(64).remainder(32).view(1, -1),
                    past_key_values=cache, use_cache=True, return_dict=True)
        stats = model.get_last_eviction_stats()
        assert stats["final_cache_lengths"] == [38] * 17
        if method in ("routed_global_only", "routed_tail_only", "routed_fixed_quota"):
            router = stats["router"]
            fraction = {"routed_global_only": 0.0, "routed_tail_only": 1.0,
                        "routed_fixed_quota": 0.5}[method]
            assert router["tail_quota"] == int(router["original_mid_keep"] * fraction + 0.5)
        if method == "routed_no_pooling":
            assert attn.latent_eviction_pool_ratio == 0
        decoded = model(torch.tensor([[1]]), past_key_values=pre.past_key_values,
                        position_ids=torch.tensor([[64]]),
                        attention_mask=torch.ones(1, 39, dtype=torch.long),
                        use_cache=True, return_dict=True)
        assert decoded.logits.shape == (1, 1, 32)
        assert torch.isfinite(decoded.logits).all()
    model.clear_eviction_experiment_state()


def test_switching_back_to_final_method_clears_ablation_options(model):
    configure_method(model, "routed_fixed_quota", 38)
    configure_method(model, "effective_support_routed", 38)
    attn = model.model.layers[16].self_attn
    assert attn.latent_eviction_fixed_tail_fraction is None
    assert attn.latent_eviction_score_smoothing_kernel == 1


def test_memory_context_preserves_greedy_predictions_and_restores_head(model):
    from experiments.decision_grade.rebuttal_longbench import generation_memory
    configure_method(model, "effective_support_routed", 38, score_queries=8)
    ids = torch.arange(64).remainder(30).view(1, -1)
    with torch.inference_mode():
        original = model.generate(ids, max_new_tokens=3, do_sample=False)
        configure_method(model, "effective_support_routed", 38, score_queries=8)
        with generation_memory(model):
            optimized = model.generate(ids, max_new_tokens=3, do_sample=False)
        assert torch.equal(original, optimized)
        assert model.lm_head(torch.zeros(1, 4, 16)).shape[1] == 4


def test_smoothed_selector_excludes_protected_recent_scores(model, monkeypatch):
    configure_method(model, "snapkv_mla_smoothed", 38, score_queries=8)
    attn = model.model.layers[16].self_attn
    scores = torch.zeros(1, 64)
    scores[0, 10] = 10
    scores[0, -6:] = 1e6
    monkeypatch.setattr(attn, "_compute_observation_window_importance", lambda *args: scores)
    latent, rope = torch.zeros(1, 1, 64, 8), torch.zeros(1, 1, 64, 4)
    indices = attn._observation_window_keep_indices(None, None, latent, rope)
    assert set(range(58, 64)).issubset(set(indices.tolist()))
    assert set(range(8, 13)).issubset(set(indices.tolist()))
