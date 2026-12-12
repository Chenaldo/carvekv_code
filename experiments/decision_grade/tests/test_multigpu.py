import copy

import pytest
import torch
from accelerate import dispatch_model
from transformers.cache_utils import DynamicCache

from experiments.decision_grade.multigpu import layer_device_map, model_devices
from experiments.decision_grade.model_adapter import configure_method
from experiments.decision_grade.rebuttal_longbench import generation_memory
from experiments.paper_tables_routed import _LazyCausalMask
from configuration_deepseek import DeepseekV2Config
from modeling_deepseek import DeepseekV2ForCausalLM, _cache_get_layer


def tiny_model():
    torch.manual_seed(73)
    config = DeepseekV2Config(vocab_size=64, hidden_size=24, intermediate_size=32,
                             num_hidden_layers=27, num_attention_heads=2,
                             kv_lora_rank=8, q_lora_rank=8, qk_rope_head_dim=4,
                             qk_nope_head_dim=4, v_head_dim=4, n_routed_experts=None,
                             max_position_embeddings=256, bos_token_id=0, eos_token_id=63,
                             pad_token_id=0, attention_dropout=0.0)
    config.rope_scaling = None
    config._attn_implementation = "eager"
    return DeepseekV2ForCausalLM(config).eval()


def test_contiguous_layer_map_does_not_replicate_the_model():
    mapping = layer_device_map(27, 14)
    assert mapping["model.embed_tokens"] == "cuda:0"
    assert mapping["model.layers.13"] == "cuda:0"
    assert mapping["model.layers.14"] == "cuda:1"
    assert mapping["model.norm"] == mapping["lm_head"] == "cuda:1"
    assert len(mapping) == 30
    for split in (0, 27):
        with pytest.raises(ValueError):
            layer_device_map(27, split)


def test_lazy_mask_transfer_only_moves_metadata():
    mask = _LazyCausalMask(batch_size=1, query_length=8, key_length=8,
                           past_key_values_length=0, device=torch.device("cpu"), dtype=torch.float32)
    moved = mask.to("cpu", non_blocking=True)
    assert isinstance(moved, _LazyCausalMask)
    assert moved.shape == mask.shape
    assert torch.equal(moved[:, :, 2:4], mask[:, :, 2:4])


def test_two_gpu_preflight_rejects_ambiguous_visibility(monkeypatch):
    from experiments.decision_grade.multigpu import require_two_gpus
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 8)
    with pytest.raises(ValueError, match="exactly two"):
        require_two_gpus()
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda i: (10 * 1024**3, 24 * 1024**3))
    with pytest.raises(ValueError, match="GiB free"):
        require_two_gpus()


def test_smoke_trajectory_uses_exact_budget_and_true_decode_length(base_model):
    from experiments.decision_grade.multigpu_smoke import smoke_trajectory
    result = smoke_trajectory(copy.deepcopy(base_model), torch.arange(64).remainder(61).view(1, -1),
                              method="effective_support_routed", decode_tokens=4, score_queries=8)
    assert result["prefill_cache_lengths"] == [38] * 27
    assert result["final_cache_lengths"] == [41] * 27
    assert len(result["generated_token_ids"]) == 4
    assert result["logits"].shape == (4, 64)


METHODS = ("full_cache", "effective_support_routed", "routed_global_only", "routed_tail_only",
           "routed_fixed_quota", "routed_rank_mean", "routed_single_l16", "routed_no_pooling",
           "snapkv_mla_adapted", "snapkv_mla_smoothed", "h2o_mla_adapted")


@pytest.fixture(scope="module")
def base_model():
    return tiny_model()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="real heterogeneous-device test needs CUDA")
@pytest.mark.parametrize("split", [8, 18])
@pytest.mark.parametrize("method", METHODS)
def test_real_cpu_cuda_split_matches_unsharded_logits_and_cache(base_model, split, method):
    # main_device=cpu prevents Accelerate from turning CPU modules into GPU offload.
    reference = copy.deepcopy(base_model)
    sharded = dispatch_model(copy.deepcopy(base_model),
                             layer_device_map(27, split, devices=("cpu", "cuda:0")),
                             main_device="cpu", force_hooks=True,
                             skip_keys=["past_key_values", "past_key_value"])
    assert model_devices(sharded) == [torch.device("cpu"), torch.device("cuda:0")]
    ids = torch.arange(64).remainder(61).view(1, -1)
    caches, logits = [], []
    for model in (reference, sharded):
        configure_method(model, method, None if method == "full_cache" else 38, score_queries=8)
        cache = DynamicCache()
        with torch.inference_mode(), generation_memory(model):
            output = model(ids, attention_mask=torch.ones_like(ids), past_key_values=cache,
                           use_cache=True, return_dict=True)
            prefill = output.logits.detach().cpu()
            # Explicit true positions + physical cache mask, identical inputs across policies.
            n = cache.get_seq_length()
            output = model(torch.tensor([[3]]), position_ids=torch.tensor([[64]]),
                           attention_mask=torch.ones(1, n + 1, dtype=torch.long),
                           past_key_values=cache, use_cache=True, return_dict=True)
            logits.append((prefill, output.logits.detach().cpu()))
        caches.append(cache)
    for i in range(2):
        torch.testing.assert_close(logits[0][i], logits[1][i], rtol=1e-4, atol=1e-5)
    expected = 65 if method == "full_cache" else 39
    for layer in range(27):
        a, ar = _cache_get_layer(caches[0], layer)
        b, br = _cache_get_layer(caches[1], layer)
        assert a.shape[2] == b.shape[2] == expected
        assert b.device == torch.device("cpu" if layer < split else "cuda:0")
        torch.testing.assert_close(a, b.cpu(), rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(ar, br.cpu(), rtol=1e-4, atol=1e-5)
    del sharded, reference, caches
    torch.cuda.empty_cache()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="real generation dispatch needs CUDA")
@pytest.mark.parametrize("method", METHODS)
def test_sharded_hf_generate_matches_cpu_tokens(base_model, method):
    reference = copy.deepcopy(base_model)
    sharded = dispatch_model(copy.deepcopy(base_model),
                             layer_device_map(27, 14, devices=("cpu", "cuda:0")),
                             main_device="cpu", force_hooks=True,
                             skip_keys=["past_key_values", "past_key_value"])
    ids = torch.arange(64).remainder(61).view(1, -1)
    results = []
    for model in (reference, sharded):
        configure_method(model, method, None if method == "full_cache" else 38, score_queries=8)
        with torch.inference_mode(), generation_memory(model):
            results.append(model.generate(ids, attention_mask=torch.ones_like(ids),
                                          max_new_tokens=4, min_new_tokens=4, do_sample=False).cpu())
    assert torch.equal(results[0], results[1])
    del sharded, reference
    torch.cuda.empty_cache()
