from types import SimpleNamespace

import pytest
import torch
from transformers.generation import GenerationMixin

from modeling_deepseek import (
    DeepseekV2ForCausalLM,
    _cache_get_layer,
    _cache_lengths_for_generation,
    _cache_set_layer,
    _chunked_latent_attention,
    _visibility_observer_components,
)
from experiments.decision_grade.model_adapter import configure_method


def test_causal_lm_explicitly_supports_generation_on_transformers_450_plus():
    assert issubclass(DeepseekV2ForCausalLM, GenerationMixin)


def test_generation_cache_lengths_support_modern_dynamic_cache_api():
    class ModernCache:
        def get_seq_length(self):
            return 7

        def get_max_cache_shape(self):
            return -1

    assert _cache_lengths_for_generation(ModernCache()) == (7, 7, None)


def test_generation_cache_lengths_preserve_legacy_seen_token_count():
    class LegacyCache:
        seen_tokens=9

        def get_seq_length(self):
            return 7

        def get_max_length(self):
            return 12

    assert _cache_lengths_for_generation(LegacyCache()) == (7, 9, 12)


def test_cache_layer_access_supports_modern_layers_layout():
    from transformers.cache_utils import DynamicCache

    cache=DynamicCache()
    keys=torch.zeros(1,1,3,4)
    values=torch.ones(1,1,3,2)
    cache.update(keys,values,0)
    read_keys,read_values=_cache_get_layer(cache,0)
    assert torch.equal(read_keys,keys)
    assert torch.equal(read_values,values)

    shorter_keys=keys[:,:,:2]
    shorter_values=values[:,:,:2]
    _cache_set_layer(cache,0,shorter_keys,shorter_values)
    read_keys,read_values=_cache_get_layer(cache,0)
    assert torch.equal(read_keys,shorter_keys)
    assert torch.equal(read_values,shorter_values)
    assert cache.get_seq_length(0)==2


def test_cache_layer_access_supports_legacy_key_cache_layout():
    cache=SimpleNamespace(
        key_cache=[torch.zeros(1,1,3,4)],
        value_cache=[torch.ones(1,1,3,2)],
    )
    keys,values=_cache_get_layer(cache,0)
    _cache_set_layer(cache,0,keys[:,:,:1],values[:,:,:1])
    assert cache.key_cache[0].shape[2]==1
    assert cache.value_cache[0].shape[2]==1


def test_chunked_latent_attention_matches_monolithic_attention():
    torch.manual_seed(4)
    q_abs=torch.randn(1,2,5,3)
    q_pe=torch.randn(1,2,5,2)
    cached_latent=torch.randn(1,1,5,3)
    cached_kpe=torch.randn(1,1,5,2)
    causal=torch.triu(torch.full((5,5),float("-inf")),diagonal=1)
    mask=causal.view(1,1,5,5)
    scale=0.37

    logits=(
        torch.matmul(q_abs,cached_latent.transpose(-1,-2))
        + torch.matmul(q_pe,cached_kpe.transpose(-1,-2))
    )*scale+mask
    expected_weights=torch.softmax(logits,dim=-1,dtype=torch.float32)
    expected_latent=torch.matmul(expected_weights,cached_latent)

    actual_latent,actual_weights=_chunked_latent_attention(
        q_abs,q_pe,cached_latent,cached_kpe,mask,
        softmax_scale=scale,chunk_size=2,dropout_p=0.0,
        training=False,output_attentions=True,
    )
    assert torch.allclose(actual_weights,expected_weights,atol=1e-6)
    assert torch.allclose(actual_latent,expected_latent,atol=1e-6)


def _fake_model(n_layers=4):
    layers = [SimpleNamespace(self_attn=SimpleNamespace(layer_idx=i)) for i in range(n_layers)]
    return SimpleNamespace(model=SimpleNamespace(layers=layers))


def test_named_configuration_reaches_every_attention_layer():
    model = _fake_model()
    DeepseekV2ForCausalLM.configure_eviction_experiment(
        model,
        method="single_l6",
        enabled=True,
        target_cache_size=80,
        score_queries=64,
    )
    for layer in model.model.layers:
        attn = layer.self_attn
        assert attn.latent_eviction is True
        assert attn.latent_eviction_score_layers == [6]
        assert attn.latent_eviction_decision_layer == 6
        assert attn.latent_eviction_target_cache_size == 80


def test_observer_is_shared_and_cleanup_removes_it():
    model = _fake_model()
    received = []
    DeepseekV2ForCausalLM.configure_importance_observer(
        model, layers=[0, 2], callback=lambda record: received.append(record), seed=9,
    )
    states = [layer.self_attn._latent_importance_observer for layer in model.model.layers]
    assert states[0] is states[1] is states[2] is states[3]
    assert states[0]["layers"] == {0, 2}
    assert states[0]["sample_positions"] == {}

    DeepseekV2ForCausalLM.clear_eviction_experiment_state(model)
    assert all(layer.self_attn._latent_importance_observer is None for layer in model.model.layers)


def test_observer_can_request_final_rope_stratified_score_path():
    model = _fake_model()
    DeepseekV2ForCausalLM.configure_importance_observer(
        model,
        layers=[0, 2],
        callback=lambda record: None,
        seed=9,
        rope_complete=True,
        query_sampling="stratified",
    )
    for layer in model.model.layers:
        attn = layer.self_attn
        assert attn.latent_eviction_rope_complete_score is True
        assert attn.latent_eviction_query_sampling == "stratified"


def test_visibility_observer_components_preserve_raw_mass_and_eligibility():
    probabilities = torch.tensor(
        [[
            [[1.0, 0.0, 0.0], [0.25, 0.75, 0.0]],
            [[1.0, 0.0, 0.0], [0.50, 0.50, 0.0]],
        ]]
    )
    causal_mask = torch.tensor(
        [[False, True, True], [False, False, True]]
    )
    value_norm = torch.tensor([[2.0, 3.0, 4.0]])

    components = _visibility_observer_components(
        probabilities, value_norm, causal_mask
    )

    assert torch.allclose(
        components["attention_mass"], torch.tensor([[1.375, 0.625, 0.0]])
    )
    assert torch.allclose(
        components["value_norm"], torch.tensor([[2.0, 3.0, 4.0]])
    )
    assert torch.allclose(
        components["scores"], torch.tensor([[2.75, 1.875, 0.0]])
    )
    assert components["eligibility"].tolist() == [[2, 1, 0]]


def test_last_eviction_stats_are_copied():
    model = _fake_model(2)
    model.model.layers[0].self_attn._latent_last_eviction_stats = {"final_cache_length": 60}
    model.model.layers[1].self_attn._latent_last_eviction_stats = {"final_cache_length": 60}
    stats = DeepseekV2ForCausalLM.get_last_eviction_stats(model)
    assert stats["final_cache_lengths"] == [60, 60]
    stats["per_layer"][0]["final_cache_length"] = 1
    assert model.model.layers[0].self_attn._latent_last_eviction_stats["final_cache_length"] == 60


def test_last_eviction_stats_include_shared_adaptive_budget_diagnostics():
    model = _fake_model(1)
    DeepseekV2ForCausalLM.configure_eviction_experiment(
        model, method="effective_support_routed", target_cache_size=None
    )
    state = model.model.layers[0].self_attn._latent_experiment_state
    state["per_layer"][0] = {"layer_idx": 0, "final_cache_length": 60}
    state["adaptive_budget"] = {"knee_k": 20, "coverage_k": 24, "keep_k": 24}

    stats = DeepseekV2ForCausalLM.get_last_eviction_stats(model)

    assert stats["adaptive_budget"] == {
        "knee_k": 20,
        "coverage_k": 24,
        "keep_k": 24,
    }


def test_observer_records_detached_cpu_scores():
    model = _fake_model(1)
    received = []
    DeepseekV2ForCausalLM.configure_importance_observer(
        model, layers=[0], callback=received.append, seed=3,
    )
    state = model.model.layers[0].self_attn._latent_importance_observer
    scores = torch.tensor([[1.0, 2.0]], requires_grad=True)
    DeepseekV2ForCausalLM._notify_importance_observer(model, 0, scores, torch.tensor([0, 1]))
    assert received[0]["scores"].device.type == "cpu"
    assert received[0]["scores"].requires_grad is False
    assert received[0]["sample_positions"].tolist() == [0, 1]


def test_snapkv_name_selects_observation_window_mode():
    model = _fake_model()
    DeepseekV2ForCausalLM.configure_eviction_experiment(
        model, method="snapkv_mla_adapted", target_cache_size=60,
    )
    assert all(layer.self_attn.latent_eviction_mode == "snapkv" for layer in model.model.layers)


def test_h2o_mla_name_selects_prompt_wide_heavy_hitter_mode():
    model = _fake_model()
    DeepseekV2ForCausalLM.configure_eviction_experiment(
        model, method="h2o_mla_adapted", target_cache_size=60,
    )
    assert all(layer.self_attn.latent_eviction_mode == "h2o" for layer in model.model.layers)


def test_snapkv_mla_metadata_makes_the_adaptation_auditable():
    class Configurable:
        def configure_eviction_experiment(self, **kwargs):
            self.configuration = kwargs

    metadata = configure_method(
        Configurable(), "snapkv_mla_adapted", target_entries=60, score_queries=512,
    )
    assert metadata["observation_window_queries"] == 512
    assert metadata["uses_absorbed_content_logits"] is True
    assert metadata["uses_decoupled_rope_logits"] is True
    assert metadata["shared_latent_mask"] is True
    assert metadata["persistent_expanded_kv"] is False


def test_h2o_mla_metadata_makes_the_adaptation_auditable():
    class Configurable:
        def configure_eviction_experiment(self, **kwargs):
            self.configuration = kwargs

    metadata = configure_method(
        Configurable(), "h2o_mla_adapted", target_entries=60, score_queries=512,
    )
    assert metadata["heavy_hitter_queries"] == 512
    assert metadata["query_sampling"] == "prompt_wide_stratified"
    assert metadata["uses_absorbed_content_logits"] is True
    assert metadata["uses_decoupled_rope_logits"] is True
    assert metadata["persistent_expanded_kv"] is False
