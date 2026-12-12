import pytest
import torch

from configuration_deepseek import DeepseekV2Config
from modeling_deepseek import DeepseekV2ForCausalLM, _cache_get_layer, _decode_commit


def tiny_model():
    torch.manual_seed(7)
    config = DeepseekV2Config(
        vocab_size=40, hidden_size=16, intermediate_size=24,
        num_hidden_layers=3, num_attention_heads=2, num_key_value_heads=2,
        kv_lora_rank=8, q_lora_rank=None, qk_nope_head_dim=4,
        qk_rope_head_dim=4, v_head_dim=4, max_position_embeddings=128,
        n_routed_experts=None, attention_dropout=0.0,
        bos_token_id=1, eos_token_id=39, pad_token_id=0,
    )
    config._attn_implementation = 'eager'
    # Transformers 5 normalizes absent RoPE to a dict; this legacy model expects None.
    config.rope_scaling = None
    model = DeepseekV2ForCausalLM(config).eval()
    model.configure_latent_eviction(enabled=False)
    return model


def configure(model, **kwargs):
    options = dict(max_cache_entries=10, eviction_chunk=3, sink_tokens=1,
                   recent_tokens=2, score_layers=[0, 1, 2], decay=0.9)
    options.update(kwargs)
    model.configure_decode_eviction(**options)


def test_decode_configuration_exists():
    assert hasattr(DeepseekV2ForCausalLM, 'configure_decode_eviction')


def test_normalized_exposure_preserves_a_newly_observed_important_history_token():
    from types import SimpleNamespace
    original = torch.arange(16).view(1, 1, 8, 2).float()
    cache = SimpleNamespace(key_cache=[original.clone(), original.clone() + 100],
                            value_cache=[original.clone() + 1000, original.clone() + 1100])
    # Token 1 has little exposure but high normalized attention, unlike raw cumulative mass.
    u = torch.tensor([0., .009, .8, .07, .1, .05, 0., 0.])
    z = torch.tensor([1., .01, 1., 1., 1., 1., 1., 1.])
    cache._decode_eviction_state = dict(positions=torch.arange(8), true_length=8,
        u={0:u.clone(), 1:u.clone()}, z={0:z.clone(), 1:z.clone()}, evictions=0)
    config = dict(max_cache_entries=8, eviction_chunk=3, policy='committee_ema',
                  online_layers=[0, 1], sink_tokens=1, recent_tokens=2)
    _decode_commit(cache, config, initial=False)
    assert cache._decode_eviction_state['positions'].tolist() == [0, 1, 2, 6, 7]
    assert torch.equal(cache.key_cache[0], original[:, :, [0, 1, 2, 6, 7]])
    assert torch.equal(cache.value_cache[1], original[:, :, [0, 1, 2, 6, 7]] + 1100)


@torch.inference_mode()
def test_observer_does_not_change_logits_without_pruning():
    model = tiny_model()
    ids = torch.tensor([[1, 4, 5, 2]])
    reference = model(ids, use_cache=True)
    configure(model, max_cache_entries=100)
    observed = model(ids, use_cache=True)
    torch.testing.assert_close(observed.logits, reference.logits)
    a = model(torch.tensor([[6]]), past_key_values=observed.past_key_values, use_cache=True)
    model.configure_decode_eviction(enabled=False)
    b = model(torch.tensor([[6]]), past_key_values=reference.past_key_values,
              position_ids=torch.tensor([[4]]), attention_mask=torch.ones(1, 5), use_cache=True)
    torch.testing.assert_close(a.logits, b.logits)


@pytest.mark.parametrize('policy', ['committee_ema', 'single_ema', 'h2o', 'random', 'streaming'])
@torch.inference_mode()
def test_repeated_eviction_keeps_positions_and_tracks_aligned(policy):
    model = tiny_model()
    configure(model, policy=policy)
    out = model(torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]]), use_cache=True)
    cache = out.past_key_values
    assert cache.get_seq_length() == 7
    for step in range(15):
        old = {i: tuple(x.clone() for x in _cache_get_layer(cache, i)) for i in range(3)}
        old_positions = cache._decode_eviction_state['positions'].clone()
        out = model(torch.tensor([[step % 20 + 1]]), past_key_values=cache, use_cache=True)
        state = cache._decode_eviction_state
        positions = state['positions']
        assert state['true_length'] == 13 + step
        assert positions[0] == 0
        assert positions[-2:].tolist() == [11 + step, 12 + step]
        assert positions.unique().numel() == positions.numel()
        assert positions.numel() <= 10
        for layer in range(3):
            keys, rope = _cache_get_layer(cache, layer)
            assert keys.shape[2] == rope.shape[2] == positions.numel()
            # Existing states must be gathered identically on both tracks, never re-rotated.
            for new_idx, pos in enumerate(positions.tolist()):
                matches = (old_positions == pos).nonzero().flatten()
                if matches.numel():
                    idx = matches.item()
                    torch.testing.assert_close(keys[:, :, new_idx], old[layer][0][:, :, idx])
                    torch.testing.assert_close(rope[:, :, new_idx], old[layer][1][:, :, idx])
        for value in state['u'].values():
            assert value.shape == positions.shape
    assert model.get_decode_eviction_stats(cache)['evictions'] >= 5


@torch.inference_mode()
def test_new_request_resets_cache_state_and_initialization_is_policy_independent():
    model = tiny_model()
    prompt = torch.arange(1, 14).unsqueeze(0)
    positions = []
    for policy in ['streaming', 'committee_ema', 'random']:
        configure(model, policy=policy)
        cache = model(prompt, use_cache=True).past_key_values
        positions.append(cache._decode_eviction_state['positions'])
        assert model.get_decode_eviction_stats(cache)['decode_steps'] == 0
    assert all(torch.equal(positions[0], p) for p in positions[1:])


@torch.inference_mode()
def test_generate_matches_manual_decode_after_multiple_evictions():
    model = tiny_model()
    configure(model)
    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]])
    output = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=9,
                            do_sample=False, eos_token_id=None)
    configure(model)
    manual = ids.clone()
    cache = None
    for _ in range(9):
        args = model.prepare_inputs_for_generation(manual, past_key_values=cache,
                                                  attention_mask=torch.ones_like(manual), use_cache=True)
        result = model(**args)
        cache = result.past_key_values
        manual = torch.cat([manual, result.logits[:, -1].argmax(-1, keepdim=True)], -1)
    assert torch.equal(output, manual)


@pytest.mark.parametrize('options', [dict(eviction_chunk=0), dict(decay=1.0),
    dict(max_cache_entries=3, recent_tokens=2), dict(score_layers=[9]), dict(policy='bad')])
def test_invalid_configurations_fail_early(options):
    with pytest.raises(ValueError):
        configure(tiny_model(), **options)


@torch.inference_mode()
def test_unsupported_batch_padding_and_chunked_decode_fail_explicitly():
    model = tiny_model()
    configure(model)
    with pytest.raises(ValueError, match='batch'):
        model(torch.ones(2, 4, dtype=torch.long), use_cache=True)
    with pytest.raises(ValueError, match='padding'):
        model(torch.ones(1, 4, dtype=torch.long), attention_mask=torch.tensor([[0, 1, 1, 1]]), use_cache=True)
    cache = model(torch.tensor([[1, 2, 3]]), use_cache=True).past_key_values
    with pytest.raises(ValueError, match='single'):
        model(torch.tensor([[4, 5]]), past_key_values=cache, use_cache=True)


@torch.inference_mode()
def test_wrong_position_is_rejected_before_mutating_cache_state():
    model = tiny_model()
    configure(model)
    cache = model(torch.tensor([[1, 2, 3]]), use_cache=True).past_key_values
    with pytest.raises(ValueError, match='absolute'):
        model(torch.tensor([[4]]), position_ids=torch.tensor([[2]]),
              past_key_values=cache, use_cache=True)
    assert cache._decode_eviction_state['true_length'] == 3
    assert cache._decode_eviction_state['positions'].numel() == 3


@torch.inference_mode()
def test_prefill_only_is_same_initialization_but_not_bounded():
    model = tiny_model()
    configure(model, policy='prefill_only')
    cache = model(torch.arange(1, 13).unsqueeze(0), use_cache=True).past_key_values
    for _ in range(8):
        cache = model(torch.tensor([[3]]), past_key_values=cache, use_cache=True).past_key_values
    assert cache.get_seq_length() == 15
    assert model.get_decode_eviction_stats(cache)['evictions'] == 0


@torch.inference_mode()
def test_online_layer_ablation_preserves_prefill_keep_set():
    model = tiny_model()
    prompt = torch.arange(1, 14).unsqueeze(0)
    configure(model)
    full = model(prompt, use_cache=True).past_key_values
    configure(model, online_score_layers=[2])
    small = model(prompt, use_cache=True).past_key_values
    assert torch.equal(full._decode_eviction_state['positions'], small._decode_eviction_state['positions'])
    assert list(small._decode_eviction_state['u']) == [2]


@torch.inference_mode()
def test_stats_belong_to_cache_even_after_reconfiguration():
    model = tiny_model()
    configure(model)
    cache = model(torch.tensor([[1, 2, 3]]), use_cache=True).past_key_values
    model.configure_decode_eviction(enabled=False)
    assert model.get_decode_eviction_stats(cache)['policy'] == 'committee_ema'
    configure(model, policy='random')
    assert model.get_decode_eviction_stats(cache)['policy'] == 'committee_ema'


def test_disabling_decode_restores_legacy_prefill_settings():
    model = tiny_model()
    original = model.model.layers[0].self_attn.latent_eviction_recent_tokens
    configure(model)
    model.configure_decode_eviction(enabled=False)
    assert model.model.layers[0].self_attn.latent_eviction_recent_tokens == original


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable')
@torch.inference_mode()
def test_bfloat16_cuda_smoke():
    model = tiny_model().to(device='cuda', dtype=torch.bfloat16)
    configure(model)
    cache = model(torch.arange(1, 13, device='cuda').unsqueeze(0), use_cache=True).past_key_values
    for _ in range(8):
        result = model(torch.tensor([[3]], device='cuda'), past_key_values=cache, use_cache=True)
        cache = result.past_key_values
        assert torch.isfinite(result.logits).all()
    assert model.get_decode_eviction_stats(cache)['evictions'] >= 2
