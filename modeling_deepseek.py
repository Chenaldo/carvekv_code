# coding=utf-8
# Copyright 2023 DeepSeek-AI and The HuggingFace Inc. team. All rights reserved.
#
# This code is based on EleutherAI's GPT-NeoX library and the GPT-NeoX
# and OPT implementations in this library. It has been modified from its
# original forms to accommodate minor architectural differences compared
# to GPT-NeoX and OPT used by the Meta AI team that trained the model.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
""" PyTorch DeepSeek model."""
import copy
import math
import warnings
from typing import List, Optional, Tuple, Union

import torch
import torch.nn.functional as F
import torch.utils.checkpoint
from torch import nn
from torch.nn import BCEWithLogitsLoss, CrossEntropyLoss, MSELoss

from transformers.activations import ACT2FN
from transformers.cache_utils import Cache, DynamicCache
from transformers.generation import GenerationMixin
from transformers.modeling_attn_mask_utils import (
    AttentionMaskConverter,
    _prepare_4d_attention_mask,
    _prepare_4d_causal_attention_mask,
)
from transformers.modeling_outputs import (
    BaseModelOutputWithPast,
    CausalLMOutputWithPast,
    SequenceClassifierOutputWithPast,
)
from transformers.modeling_utils import PreTrainedModel
from transformers.pytorch_utils import (
    ALL_LAYERNORM_LAYERS,
    is_torch_greater_or_equal_than_1_13,
)
from transformers.utils import (
    add_start_docstrings,
    add_start_docstrings_to_model_forward,
    is_flash_attn_2_available,
    is_flash_attn_greater_or_equal_2_10,
    logging,
    replace_return_docstrings,
)
try:
    from transformers.utils.import_utils import is_torch_fx_available
except ImportError:
    # ``is_torch_fx_available`` was removed in Transformers 5.x.  FX ships
    # with every supported PyTorch release, so checking the module directly is
    # equivalent to the older Transformers helper.
    def is_torch_fx_available():
        try:
            import torch.fx  # noqa: F401
        except ImportError:
            return False
        return True

try:
    from .configuration_deepseek import DeepseekV2Config
except ImportError:
    # Permit direct local imports used by the experiment suite while retaining
    # the relative import required by AutoModel ``trust_remote_code`` loading.
    from configuration_deepseek import DeepseekV2Config
import torch.distributed as dist
import numpy as np

if is_flash_attn_2_available():
    from flash_attn import flash_attn_func, flash_attn_varlen_func  # type: ignore
    from flash_attn.bert_padding import index_first_axis, pad_input, unpad_input  # noqa  # type: ignore


# This makes `_prepare_4d_causal_attention_mask` a leaf function in the FX graph.
# It means that the function will not be traced through and simply appear as a node in the graph.
if is_torch_fx_available():
    if not is_torch_greater_or_equal_than_1_13:
        import torch.fx

    _prepare_4d_causal_attention_mask = torch.fx.wrap(_prepare_4d_causal_attention_mask)


logger = logging.get_logger(__name__)

_CONFIG_FOR_DOC = "DeepseekV2Config"


def _percentile_rank(scores: torch.Tensor) -> torch.Tensor:
    """Return per-row ranks with deterministic, stable ordinal tie ordering."""
    if scores.ndim != 2:
        raise ValueError("scores must be a 2D tensor")
    width = scores.shape[-1]
    if width == 0:
        return scores.float()
    if width == 1:
        return torch.ones_like(scores, dtype=torch.float32)
    order = torch.argsort(scores, dim=-1, stable=True)
    ranks = torch.empty_like(order, dtype=torch.float32)
    values = torch.arange(width, device=scores.device, dtype=torch.float32)
    ranks.scatter_(1, order, values.unsqueeze(0).expand_as(ranks))
    return ranks / float(width - 1)


def _rank_fuse_scores(
    committee: torch.Tensor,
    tail: torch.Tensor,
    tail_lambda: float,
) -> torch.Tensor:
    """Fuse committee and tail scores by convexly combining percentile ranks.

    Inputs must be 2D tensors with identical shapes and devices. Each score
    source is rank-normalized independently, and the returned fused scores are
    float32 on the shared input device.
    """
    if committee.shape != tail.shape:
        raise ValueError("committee and tail scores must have identical shapes")
    if not 0.0 <= tail_lambda <= 1.0:
        raise ValueError("tail_lambda must be between 0 and 1")
    return (
        (1.0 - tail_lambda) * _percentile_rank(committee)
        + tail_lambda * _percentile_rank(tail)
    )


def _effective_support_route(
    tail_scores: torch.Tensor,
    keep_count: int,
) -> Tuple[float, float, int]:
    """Return ``(alpha, effective_support, tail_quota)`` for one sequence."""
    if tail_scores.ndim != 2 or tail_scores.shape[0] != 1:
        raise ValueError("tail_scores must have shape [1, n]")
    width = int(tail_scores.shape[1])
    keep_count = int(keep_count)
    if width < 1 or not 0 <= keep_count < width:
        raise ValueError("keep_count must be in [0, n)")
    if not bool(torch.isfinite(tail_scores).all()) or bool((tail_scores < 0).any()):
        raise ValueError("tail_scores must be finite and non-negative")

    scores = tail_scores.to(dtype=torch.float64)
    total = scores.sum()
    if float(total.item()) == 0.0:
        return 0.0, float(width), 0

    probabilities = scores / total
    positive = probabilities > 0
    entropy = -(probabilities[positive] * probabilities[positive].log()).sum()
    effective_support = float(entropy.exp().clamp(1.0, float(width)).item())
    if keep_count == 0:
        return 0.0, effective_support, 0

    tail_quota = min(
        keep_count,
        int(math.floor(effective_support + 0.5)),
    )
    alpha = float(tail_quota) / float(keep_count)
    return alpha, effective_support, tail_quota


def _visibility_observer_components(
    attention_probs: torch.Tensor,
    value_norm: Optional[torch.Tensor],
    causal_mask: torch.Tensor,
) -> dict:
    """Return detached-ready score components for causal-visibility analysis."""
    if attention_probs.ndim != 4 or causal_mask.ndim != 2:
        raise ValueError("attention_probs and causal_mask have invalid ranks")
    if attention_probs.shape[-2:] != causal_mask.shape:
        raise ValueError("attention probabilities and causal mask do not align")
    attention_mass = attention_probs.sum(dim=2).mean(dim=1)
    if value_norm is None:
        value_norm = torch.ones_like(attention_mass)
    if value_norm.shape != attention_mass.shape:
        raise ValueError("value norm does not match attention columns")
    eligibility = (~causal_mask).sum(dim=0).to(torch.long)
    eligibility = eligibility.unsqueeze(0).expand(attention_mass.shape[0], -1)
    return {
        "attention_mass": attention_mass,
        "value_norm": value_norm,
        "scores": attention_mass * value_norm,
        "eligibility": eligibility,
    }


def _quota_select_indices(
    tail_scores: torch.Tensor,
    global_scores: torch.Tensor,
    tail_quota: int,
    keep_count: int,
) -> torch.Tensor:
    """Select a stable tail quota, then fill remaining slots globally."""
    if tail_scores.shape != global_scores.shape:
        raise ValueError("tail and global scores must have identical shapes")
    if tail_scores.ndim != 2 or tail_scores.shape[0] != 1:
        raise ValueError("score tensors must have shape [1, n]")
    if not bool(torch.isfinite(tail_scores).all()) or not bool(
        torch.isfinite(global_scores).all()
    ):
        raise ValueError("score tensors must be finite")

    width = int(tail_scores.shape[1])
    tail_quota = int(tail_quota)
    keep_count = int(keep_count)
    if not 0 <= tail_quota <= keep_count <= width:
        raise ValueError("quotas must satisfy 0 <= tail_quota <= keep_count <= n")

    tail_order = torch.argsort(tail_scores[0], descending=True, stable=True)
    tail_indices = tail_order[:tail_quota]
    selected = torch.zeros(width, dtype=torch.bool, device=tail_scores.device)
    selected[tail_indices] = True

    global_order = torch.argsort(global_scores[0], descending=True, stable=True)
    global_candidates = global_order[~selected[global_order]]
    global_indices = global_candidates[: keep_count - tail_quota]
    return torch.cat([tail_indices, global_indices]).sort().values.unsqueeze(0)


def _stratified_query_positions(
    n_mid: int,
    count: int,
    device: torch.device,
) -> torch.Tensor:
    """Choose deterministic midpoint queries spanning the full mid interval."""
    if n_mid < 1 or count < 1:
        raise ValueError("n_mid and count must be positive")
    count = min(int(count), int(n_mid))
    centers = (torch.arange(count, device=device, dtype=torch.float32) + 0.5)
    return torch.floor(centers * float(n_mid) / float(count)).long()


def _aggregate_committee_scores(
    scores: List[torch.Tensor],
    mode: str,
) -> torch.Tensor:
    """Aggregate layer scores with raw mean or rank-calibrated coverage."""
    if not scores:
        raise ValueError("committee scores must not be empty")
    if any(score.shape != scores[0].shape for score in scores[1:]):
        raise ValueError("committee score tensors must have identical shapes")
    if mode == "raw_mean":
        return torch.stack(scores, dim=0).mean(dim=0)

    ranked = torch.stack([_percentile_rank(score) for score in scores], dim=0)
    rank_mean = ranked.mean(dim=0)
    if mode == "rank_mean":
        return rank_mean
    if mode == "rank_coverage":
        top_count = min(2, ranked.shape[0])
        top_mean = ranked.topk(top_count, dim=0).values.mean(dim=0)
        return 0.5 * rank_mean + 0.5 * top_mean
    raise ValueError(f"unknown committee aggregation mode: {mode}")


def _cache_lengths_for_generation(cache):
    """Read DynamicCache lengths across Transformers 4.x cache API revisions."""
    cache_length = int(cache.get_seq_length())
    past_length = getattr(cache, "seen_tokens", None)
    if past_length is None:
        past_length = getattr(cache, "_seen_tokens", None)
    if past_length is None:
        past_length = cache_length

    if hasattr(cache, "get_max_cache_shape"):
        max_cache_length = cache.get_max_cache_shape()
    elif hasattr(cache, "get_max_length"):
        max_cache_length = cache.get_max_length()
    else:
        max_cache_length = None
    if max_cache_length is not None and int(max_cache_length) < 0:
        max_cache_length = None
    return cache_length, int(past_length), (
        None if max_cache_length is None else int(max_cache_length)
    )


def _cache_layer_count(cache):
    if hasattr(cache, "key_cache"):
        return len(cache.key_cache)
    if hasattr(cache, "layers"):
        return len(cache.layers)
    return len(cache)


def _cache_get_layer(cache, layer_idx):
    """Return one cache layer across legacy and layered DynamicCache layouts."""
    if hasattr(cache, "key_cache"):
        return cache.key_cache[layer_idx], cache.value_cache[layer_idx]
    if hasattr(cache, "layers"):
        layer = cache.layers[layer_idx]
        return layer.keys, layer.values
    return cache[layer_idx][:2]


def _cache_set_layer(cache, layer_idx, keys, values):
    """Replace one dynamic cache layer without depending on HF's storage layout."""
    if hasattr(cache, "key_cache"):
        cache.key_cache[layer_idx] = keys
        cache.value_cache[layer_idx] = values
        return
    if hasattr(cache, "layers"):
        layer = cache.layers[layer_idx]
        layer.keys = keys
        layer.values = values
        if hasattr(layer, "is_initialized"):
            layer.is_initialized = True
        return
    raise TypeError(f"unsupported cache layout: {type(cache).__name__}")


def _chunked_latent_attention(
    q_abs,
    q_pe,
    cached_latent,
    cached_kpe,
    attention_mask,
    *,
    softmax_scale,
    chunk_size,
    dropout_p,
    training,
    output_attentions,
    score_callback=None,
):
    """Compute exact latent attention without materializing the full Q-by-K map."""
    weighted_chunks = []
    attention_chunks = [] if output_attentions else None
    latent_t = cached_latent.transpose(-1, -2)
    kpe_t = cached_kpe.transpose(-1, -2)
    query_length = q_abs.shape[2]
    for start in range(0, query_length, int(chunk_size)):
        stop = min(query_length, start + int(chunk_size))
        weights = (
            torch.matmul(q_abs[:, :, start:stop], latent_t)
            + torch.matmul(q_pe[:, :, start:stop], kpe_t)
        ) * softmax_scale
        if attention_mask is not None:
            weights = weights + attention_mask[:, :, start:stop].to(weights.device)
        weights = nn.functional.softmax(
            weights, dim=-1, dtype=torch.float32
        ).to(q_abs.dtype)
        if score_callback is not None:
            score_callback(weights.detach().float().mean(dim=1).sum(dim=1))
        weights = nn.functional.dropout(
            weights, p=dropout_p, training=training
        )
        weighted_chunks.append(torch.matmul(weights, cached_latent))
        if attention_chunks is not None:
            attention_chunks.append(weights)
    weighted_latent = torch.cat(weighted_chunks, dim=2)
    attention_weights = (
        torch.cat(attention_chunks, dim=2)
        if attention_chunks is not None else None
    )
    return weighted_latent, attention_weights


def _decode_select_indices(positions, scores, target, sink_tokens, recent_tokens, true_length):
    """Protect original positions and select history with deterministic tie breaking."""
    protected = (positions < sink_tokens) | (positions >= true_length - recent_tokens)
    protected_idx = protected.nonzero(as_tuple=False).flatten()
    candidates = (~protected).nonzero(as_tuple=False).flatten()
    remaining = target - protected_idx.numel()
    if remaining < 0:
        raise ValueError('decode cache target cannot hold protected tokens')
    order = torch.argsort(scores[candidates], descending=True, stable=True)
    keep = torch.cat([protected_idx, candidates[order[:remaining]]])
    return keep.sort().values


def _decode_commit(cache, config, initial):
    """Commit a single shared gather only after every decoder layer has finished."""
    state = cache._decode_eviction_state
    positions = state['positions']
    size = positions.numel()
    target = config['max_cache_entries'] - config['eviction_chunk']
    if initial:
        scores_list = list(state.pop('prefill_scores').values())
        scores = (_aggregate_committee_scores(scores_list, 'rank_coverage')[0]
                  if scores_list else positions.float())
        should_prune = size > target
    else:
        should_prune = config['policy'] != 'prefill_only' and size >= config['max_cache_entries']
        scores = None
        if should_prune:
            policy = config['policy']
            if policy == 'streaming':
                scores = positions.float()
            elif policy == 'random':
                scores = torch.rand(size, generator=state['generator']).to(positions.device)
            else:
                layer_scores = []
                for layer in config['online_layers']:
                    value = state['u'][layer]
                    if policy != 'h2o':
                        value = value / state['z'][layer].clamp_min(1e-12)
                    layer_scores.append(value.unsqueeze(0))
                scores = _aggregate_committee_scores(layer_scores, 'rank_coverage')[0]
    state['last_evicted'] = 0
    if should_prune:
        keep = _decode_select_indices(positions, scores, target, config['sink_tokens'],
                                      config['recent_tokens'], state['true_length'])
        # All layers and both latent/RoPE tracks must have identical index semantics.
        for layer in range(_cache_layer_count(cache)):
            keys, rope = _cache_get_layer(cache, layer)
            if keys.shape[2] != size or rope.shape[2] != size:
                raise RuntimeError('decode cache layers are not aligned')
            _cache_set_layer(cache, layer, keys.index_select(2, keep), rope.index_select(2, keep))
        state['positions'] = positions.index_select(0, keep)
        for layer in state['u']:
            state['u'][layer] = state['u'][layer].index_select(0, keep)
            state['z'][layer] = state['z'][layer].index_select(0, keep)
        if initial:
            state['prefill_evicted'] = size - keep.numel()
        else:
            state['evictions'] += 1
            state['last_evicted'] = size - keep.numel()


def _get_unpad_data(attention_mask):
    seqlens_in_batch = attention_mask.sum(dim=-1, dtype=torch.int32)
    indices = torch.nonzero(attention_mask.flatten(), as_tuple=False).flatten()
    max_seqlen_in_batch = seqlens_in_batch.max().item()
    cu_seqlens = F.pad(
        torch.cumsum(seqlens_in_batch, dim=0, dtype=torch.torch.int32), (1, 0)
    )
    return (
        indices,
        cu_seqlens,
        max_seqlen_in_batch,
    )


class DeepseekV2RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        """
        DeepseekV2RMSNorm is equivalent to T5LayerNorm
        """
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


ALL_LAYERNORM_LAYERS.append(DeepseekV2RMSNorm)


class DeepseekV2RotaryEmbedding(nn.Module):
    def __init__(self, dim, max_position_embeddings=2048, base=10000, device=None):
        super().__init__()

        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base
        inv_freq = 1.0 / (
            self.base ** (torch.arange(0, self.dim, 2).float().to(device) / self.dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        # Build here to make `torch.jit.trace` work.
        self._set_cos_sin_cache(
            seq_len=max_position_embeddings,
            device=self.inv_freq.device,
            dtype=torch.get_default_dtype(),
        )
        self.max_seq_len_cached = None

    def _set_cos_sin_cache(self, seq_len, device, dtype):
        self.max_seq_len_cached = seq_len
        t = torch.arange(
            self.max_seq_len_cached, device=device, dtype=self.inv_freq.dtype
        )

        freqs = torch.outer(t, self.inv_freq.to(t.device))
        # Different from paper, but it uses a different permutation in order to obtain the same calculation
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos().to(dtype), persistent=False)
        self.register_buffer("sin_cached", emb.sin().to(dtype), persistent=False)

    def forward(self, x, seq_len=None):
        # x: [bs, num_attention_heads, seq_len, head_size]
        if self.max_seq_len_cached is None or seq_len > self.max_seq_len_cached:
            self._set_cos_sin_cache(seq_len=seq_len, device=x.device, dtype=x.dtype)

        return (
            self.cos_cached[:seq_len].to(dtype=x.dtype),
            self.sin_cached[:seq_len].to(dtype=x.dtype),
        )


# Copied from transformers.models.llama.modeling_llama.LlamaLinearScalingRotaryEmbedding with Llama->DeepseekV2
class DeepseekV2LinearScalingRotaryEmbedding(DeepseekV2RotaryEmbedding):
    """DeepseekV2RotaryEmbedding extended with linear scaling. Credits to the Reddit user /u/kaiokendev"""

    def __init__(
        self,
        dim,
        max_position_embeddings=2048,
        base=10000,
        device=None,
        scaling_factor=1.0,
    ):
        self.scaling_factor = scaling_factor
        super().__init__(dim, max_position_embeddings, base, device)

    def _set_cos_sin_cache(self, seq_len, device, dtype):
        self.max_seq_len_cached = seq_len
        t = torch.arange(
            self.max_seq_len_cached, device=device, dtype=self.inv_freq.dtype
        )
        t = t / self.scaling_factor

        freqs = torch.outer(t, self.inv_freq)
        # Different from paper, but it uses a different permutation in order to obtain the same calculation
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos().to(dtype), persistent=False)
        self.register_buffer("sin_cached", emb.sin().to(dtype), persistent=False)


# Copied from transformers.models.llama.modeling_llama.LlamaDynamicNTKScalingRotaryEmbedding with Llama->DeepseekV2
class DeepseekV2DynamicNTKScalingRotaryEmbedding(DeepseekV2RotaryEmbedding):
    """DeepseekV2RotaryEmbedding extended with Dynamic NTK scaling. Credits to the Reddit users /u/bloc97 and /u/emozilla"""

    def __init__(
        self,
        dim,
        max_position_embeddings=2048,
        base=10000,
        device=None,
        scaling_factor=1.0,
    ):
        self.scaling_factor = scaling_factor
        super().__init__(dim, max_position_embeddings, base, device)

    def _set_cos_sin_cache(self, seq_len, device, dtype):
        self.max_seq_len_cached = seq_len

        if seq_len > self.max_position_embeddings:
            base = self.base * (
                (self.scaling_factor * seq_len / self.max_position_embeddings)
                - (self.scaling_factor - 1)
            ) ** (self.dim / (self.dim - 2))
            inv_freq = 1.0 / (
                base ** (torch.arange(0, self.dim, 2).float().to(device) / self.dim)
            )
            self.register_buffer("inv_freq", inv_freq, persistent=False)

        t = torch.arange(
            self.max_seq_len_cached, device=device, dtype=self.inv_freq.dtype
        )

        freqs = torch.outer(t, self.inv_freq)
        # Different from paper, but it uses a different permutation in order to obtain the same calculation
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos().to(dtype), persistent=False)
        self.register_buffer("sin_cached", emb.sin().to(dtype), persistent=False)


# Inverse dim formula to find dim based on number of rotations
def yarn_find_correction_dim(
    num_rotations, dim, base=10000, max_position_embeddings=2048
):
    return (dim * math.log(max_position_embeddings / (num_rotations * 2 * math.pi))) / (
        2 * math.log(base)
    )


# Find dim range bounds based on rotations
def yarn_find_correction_range(
    low_rot, high_rot, dim, base=10000, max_position_embeddings=2048
):
    low = math.floor(
        yarn_find_correction_dim(low_rot, dim, base, max_position_embeddings)
    )
    high = math.ceil(
        yarn_find_correction_dim(high_rot, dim, base, max_position_embeddings)
    )
    return max(low, 0), min(high, dim - 1)  # Clamp values just in case


def yarn_get_mscale(scale=1, mscale=1):
    if scale <= 1:
        return 1.0
    return 0.1 * mscale * math.log(scale) + 1.0


def yarn_linear_ramp_mask(min, max, dim):
    if min == max:
        max += 0.001  # Prevent singularity

    linear_func = (torch.arange(dim, dtype=torch.float32) - min) / (max - min)
    ramp_func = torch.clamp(linear_func, 0, 1)
    return ramp_func


class DeepseekV2YarnRotaryEmbedding(DeepseekV2RotaryEmbedding):

    def __init__(
        self,
        dim,
        max_position_embeddings=2048,
        base=10000,
        device=None,
        scaling_factor=1.0,
        original_max_position_embeddings=4096,
        beta_fast=32,
        beta_slow=1,
        mscale=1,
        mscale_all_dim=0,
    ):
        self.scaling_factor = scaling_factor
        self.original_max_position_embeddings = original_max_position_embeddings
        self.beta_fast = beta_fast
        self.beta_slow = beta_slow
        self.mscale = mscale
        self.mscale_all_dim = mscale_all_dim
        super().__init__(dim, max_position_embeddings, base, device)

    def _set_cos_sin_cache(self, seq_len, device, dtype):
        self.max_seq_len_cached = seq_len
        dim = self.dim

        freq_extra = 1.0 / (
            self.base
            ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim)
        )
        freq_inter = 1.0 / (
            self.scaling_factor
            * self.base
            ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim)
        )

        low, high = yarn_find_correction_range(
            self.beta_fast,
            self.beta_slow,
            dim,
            self.base,
            self.original_max_position_embeddings,
        )
        inv_freq_mask = 1.0 - yarn_linear_ramp_mask(low, high, dim // 2).to(
            device=device, dtype=torch.float32
        )
        inv_freq = freq_inter * (1 - inv_freq_mask) + freq_extra * inv_freq_mask
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        t = torch.arange(seq_len, device=device, dtype=torch.float32)

        freqs = torch.outer(t, inv_freq)

        _mscale = float(
            yarn_get_mscale(self.scaling_factor, self.mscale)
            / yarn_get_mscale(self.scaling_factor, self.mscale_all_dim)
        )

        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer(
            "cos_cached", (emb.cos() * _mscale).to(dtype), persistent=False
        )
        self.register_buffer(
            "sin_cached", (emb.sin() * _mscale).to(dtype), persistent=False
        )


# Copied from transformers.models.llama.modeling_llama.rotate_half
def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


# Copied from transformers.models.llama.modeling_llama.apply_rotary_pos_emb
def apply_rotary_pos_emb(q, k, cos, sin, position_ids, unsqueeze_dim=1):
    """Applies Rotary Position Embedding to the query and key tensors.

    Args:
        q (`torch.Tensor`): The query tensor.
        k (`torch.Tensor`): The key tensor.
        cos (`torch.Tensor`): The cosine part of the rotary embedding.
        sin (`torch.Tensor`): The sine part of the rotary embedding.
        position_ids (`torch.Tensor`):
            The position indices of the tokens corresponding to the query and key tensors. For example, this can be
            used to pass offsetted position ids when working with a KV-cache.
        unsqueeze_dim (`int`, *optional*, defaults to 1):
            The 'unsqueeze_dim' argument specifies the dimension along which to unsqueeze cos[position_ids] and
            sin[position_ids] so that they can be properly broadcasted to the dimensions of q and k. For example, note
            that cos[position_ids] and sin[position_ids] have the shape [batch_size, seq_len, head_dim]. Then, if q and
            k have the shape [batch_size, heads, seq_len, head_dim], then setting unsqueeze_dim=1 makes
            cos[position_ids] and sin[position_ids] broadcastable to the shapes of q and k. Similarly, if q and k have
            the shape [batch_size, seq_len, heads, head_dim], then set unsqueeze_dim=2.
    Returns:
        `tuple(torch.Tensor)` comprising of the query and key tensors rotated using the Rotary Position Embedding.
    """
    cos = cos[position_ids].unsqueeze(unsqueeze_dim)
    sin = sin[position_ids].unsqueeze(unsqueeze_dim)

    b, h, s, d = q.shape
    q = q.view(b, h, s, d // 2, 2).transpose(4, 3).reshape(b, h, s, d)

    b, h, s, d = k.shape
    k = k.view(b, h, s, d // 2, 2).transpose(4, 3).reshape(b, h, s, d)

    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class DeepseekV2MLP(nn.Module):
    def __init__(self, config, hidden_size=None, intermediate_size=None):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size if hidden_size is None else hidden_size
        self.intermediate_size = (
            config.intermediate_size if intermediate_size is None else intermediate_size
        )

        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        return down_proj


class MoEGate(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.top_k = config.num_experts_per_tok
        self.n_routed_experts = config.n_routed_experts
        self.routed_scaling_factor = config.routed_scaling_factor
        self.scoring_func = config.scoring_func
        self.alpha = config.aux_loss_alpha
        self.seq_aux = config.seq_aux
        self.topk_method = config.topk_method
        self.n_group = config.n_group
        self.topk_group = config.topk_group

        # topk selection algorithm
        self.norm_topk_prob = config.norm_topk_prob
        self.gating_dim = config.hidden_size
        self.weight = nn.Parameter(
            torch.empty((self.n_routed_experts, self.gating_dim))
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        import torch.nn.init as init

        init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, hidden_states):
        bsz, seq_len, h = hidden_states.shape
        ### compute gating score
        hidden_states = hidden_states.view(-1, h)
        logits = F.linear(
            hidden_states.type(torch.float32), self.weight.type(torch.float32), None
        )
        if self.scoring_func == "softmax":
            scores = logits.softmax(dim=-1, dtype=torch.float32)
        else:
            raise NotImplementedError(
                f"insupportable scoring function for MoE gating: {self.scoring_func}"
            )

        ### select top-k experts
        if self.topk_method == "greedy":
            topk_weight, topk_idx = torch.topk(
                scores, k=self.top_k, dim=-1, sorted=False
            )
        elif self.topk_method == "group_limited_greedy":
            group_scores = (
                scores.view(bsz * seq_len, self.n_group, -1).max(dim=-1).values
            )  # [n, n_group]
            group_idx = torch.topk(
                group_scores, k=self.topk_group, dim=-1, sorted=False
            )[
                1
            ]  # [n, top_k_group]
            group_mask = torch.zeros_like(group_scores)  # [n, n_group]
            group_mask.scatter_(1, group_idx, 1)  # [n, n_group]
            score_mask = (
                group_mask.unsqueeze(-1)
                .expand(
                    bsz * seq_len, self.n_group, self.n_routed_experts // self.n_group
                )
                .reshape(bsz * seq_len, -1)
            )  # [n, e]
            tmp_scores = scores.masked_fill(~score_mask.bool(), 0.0)  # [n, e]
            topk_weight, topk_idx = torch.topk(
                tmp_scores, k=self.top_k, dim=-1, sorted=False
            )

        ### norm gate to sum 1
        if self.top_k > 1 and self.norm_topk_prob:
            denominator = topk_weight.sum(dim=-1, keepdim=True) + 1e-20
            topk_weight = topk_weight / denominator
        else:
            topk_weight = topk_weight * self.routed_scaling_factor
        ### expert-level computation auxiliary loss
        if self.training and self.alpha > 0.0:
            scores_for_aux = scores
            aux_topk = self.top_k
            # always compute aux loss based on the naive greedy topk method
            topk_idx_for_aux_loss = topk_idx.view(bsz, -1)
            if self.seq_aux:
                scores_for_seq_aux = scores_for_aux.view(bsz, seq_len, -1)
                ce = torch.zeros(
                    bsz, self.n_routed_experts, device=hidden_states.device
                )
                ce.scatter_add_(
                    1,
                    topk_idx_for_aux_loss,
                    torch.ones(bsz, seq_len * aux_topk, device=hidden_states.device),
                ).div_(seq_len * aux_topk / self.n_routed_experts)
                aux_loss = (ce * scores_for_seq_aux.mean(dim=1)).sum(
                    dim=1
                ).mean() * self.alpha
            else:
                mask_ce = F.one_hot(
                    topk_idx_for_aux_loss.view(-1), num_classes=self.n_routed_experts
                )
                ce = mask_ce.float().mean(0)
                Pi = scores_for_aux.mean(0)
                fi = ce * self.n_routed_experts
                aux_loss = (Pi * fi).sum() * self.alpha
        else:
            aux_loss = None
        return topk_idx, topk_weight, aux_loss


class AddAuxiliaryLoss(torch.autograd.Function):
    """
    The trick function of adding auxiliary (aux) loss,
    which includes the gradient of the aux loss during backpropagation.
    """

    @staticmethod
    def forward(ctx, x, loss):
        assert loss.numel() == 1
        ctx.dtype = loss.dtype
        ctx.required_aux_loss = loss.requires_grad
        return x

    @staticmethod
    def backward(ctx, grad_output):
        grad_loss = None
        if ctx.required_aux_loss:
            grad_loss = torch.ones(1, dtype=ctx.dtype, device=grad_output.device)
        return grad_output, grad_loss


class DeepseekV2MoE(nn.Module):
    """
    A mixed expert module containing shared experts.
    """

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.num_experts_per_tok = config.num_experts_per_tok

        if hasattr(config, "ep_size") and config.ep_size > 1:
            assert config.ep_size == dist.get_world_size()
            self.ep_size = config.ep_size
            self.experts_per_rank = config.n_routed_experts // config.ep_size
            self.ep_rank = dist.get_rank()
            self.experts = nn.ModuleList(
                [
                    (
                        DeepseekV2MLP(
                            config, intermediate_size=config.moe_intermediate_size
                        )
                        if i >= self.ep_rank * self.experts_per_rank
                        and i < (self.ep_rank + 1) * self.experts_per_rank
                        else None
                    )
                    for i in range(config.n_routed_experts)
                ]
            )
        else:
            self.ep_size = 1
            self.experts_per_rank = config.n_routed_experts
            self.ep_rank = 0
            self.experts = nn.ModuleList(
                [
                    DeepseekV2MLP(
                        config, intermediate_size=config.moe_intermediate_size
                    )
                    for i in range(config.n_routed_experts)
                ]
            )
        self.gate = MoEGate(config)
        if config.n_shared_experts is not None:
            intermediate_size = config.moe_intermediate_size * config.n_shared_experts
            self.shared_experts = DeepseekV2MLP(
                config=config, intermediate_size=intermediate_size
            )

    def forward(self, hidden_states):
        identity = hidden_states
        orig_shape = hidden_states.shape
        topk_idx, topk_weight, aux_loss = self.gate(hidden_states)
        hidden_states = hidden_states.view(-1, hidden_states.shape[-1])
        flat_topk_idx = topk_idx.view(-1)
        if self.training:
            hidden_states = hidden_states.repeat_interleave(
                self.num_experts_per_tok, dim=0
            )
            y = torch.empty_like(hidden_states)
            for i, expert in enumerate(self.experts):
                y[flat_topk_idx == i] = expert(hidden_states[flat_topk_idx == i])
            y = (y.view(*topk_weight.shape, -1) * topk_weight.unsqueeze(-1)).sum(dim=1)
            y = y.to(hidden_states.dtype).view(*orig_shape)
            y = AddAuxiliaryLoss.apply(y, aux_loss)
        else:
            y = self.moe_infer(hidden_states, topk_idx, topk_weight).view(*orig_shape)
        if self.config.n_shared_experts is not None:
            y = y + self.shared_experts(identity)
        return y

    @torch.no_grad()
    def moe_infer(self, x, topk_ids, topk_weight):
        cnts = topk_ids.new_zeros((topk_ids.shape[0], len(self.experts)))
        cnts.scatter_(1, topk_ids, 1)
        tokens_per_expert = cnts.sum(dim=0)
        idxs = topk_ids.view(-1).argsort()
        sorted_tokens = x[idxs // topk_ids.shape[1]]
        sorted_tokens_shape = sorted_tokens.shape
        if self.ep_size > 1:
            tokens_per_ep_rank = tokens_per_expert.view(self.ep_size, -1).sum(dim=1)
            tokens_per_expert_group = tokens_per_expert.new_empty(
                tokens_per_expert.shape[0]
            )
            dist.all_to_all_single(tokens_per_expert_group, tokens_per_expert)
            output_splits = (
                tokens_per_expert_group.view(self.ep_size, -1)
                .sum(1)
                .cpu()
                .numpy()
                .tolist()
            )
            gathered_tokens = sorted_tokens.new_empty(
                tokens_per_expert_group.sum(dim=0).cpu().item(), sorted_tokens.shape[1]
            )
            input_split_sizes = tokens_per_ep_rank.cpu().numpy().tolist()
            dist.all_to_all(
                list(gathered_tokens.split(output_splits)),
                list(sorted_tokens.split(input_split_sizes)),
            )
            tokens_per_expert_post_gather = tokens_per_expert_group.view(
                self.ep_size, self.experts_per_rank
            ).sum(dim=0)
            gatherd_idxs = np.zeros(shape=(gathered_tokens.shape[0],), dtype=np.int32)
            s = 0
            for i, k in enumerate(tokens_per_expert_group.cpu().numpy()):
                gatherd_idxs[s : s + k] = i % self.experts_per_rank
                s += k
            gatherd_idxs = gatherd_idxs.argsort()
            sorted_tokens = gathered_tokens[gatherd_idxs]
            tokens_per_expert = tokens_per_expert_post_gather
        tokens_per_expert = tokens_per_expert.cpu().numpy()

        outputs = []
        start_idx = 0
        for i, num_tokens in enumerate(tokens_per_expert):
            end_idx = start_idx + num_tokens
            if num_tokens == 0:
                continue
            expert = self.experts[i + self.ep_rank * self.experts_per_rank]
            tokens_for_this_expert = sorted_tokens[start_idx:end_idx]
            expert_out = expert(tokens_for_this_expert)
            outputs.append(expert_out)
            start_idx = end_idx

        outs = torch.cat(outputs, dim=0) if len(outputs) else sorted_tokens.new_empty(0)
        if self.ep_size > 1:
            new_x = torch.empty_like(outs)
            new_x[gatherd_idxs] = outs
            gathered_tokens = new_x.new_empty(*sorted_tokens_shape)
            dist.all_to_all(
                list(gathered_tokens.split(input_split_sizes)),
                list(new_x.split(output_splits)),
            )
            outs = gathered_tokens

        new_x = torch.empty_like(outs)
        new_x[idxs] = outs
        final_out = (
            new_x.view(*topk_ids.shape, -1)
            .type(topk_weight.dtype)
            .mul_(topk_weight.unsqueeze(dim=-1))
            .sum(dim=1)
            .type(new_x.dtype)
        )
        return final_out


# Copied from transformers.models.llama.modeling_llama.repeat_kv
def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    This is the equivalent of torch.repeat_interleave(x, dim=1, repeats=n_rep). The hidden states go from (batch,
    num_key_value_heads, seqlen, head_dim) to (batch, num_attention_heads, seqlen, head_dim)
    """
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(
        batch, num_key_value_heads, n_rep, slen, head_dim
    )
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def _robust_normalize(t: torch.Tensor) -> torch.Tensor:
    """Outlier-robust normalize a [B, S] tensor to (0, 1) along the sequence dim.

    Min-max collapses under Massive Outliers (an activation outlier with L2 norm
    ~100x normal would saturate to 1.0 and crush every useful token toward 0,
    which threshold-eviction would then wrongly drop). We instead use a robust
    z-score built from the MEDIAN and MAD (median absolute deviation) — neither is
    dragged by extreme outliers — then squash with a sigmoid so outliers SATURATE
    near 1.0 while ordinary tokens keep a meaningful spread around 0.5.
    """
    med = t.median(dim=-1, keepdim=True).values
    mad = (t - med).abs().median(dim=-1, keepdim=True).values
    z = (t - med) / (1.4826 * mad + 1e-6)          # 1.4826: MAD->std consistency
    return torch.sigmoid(z)




# Copied from transformers.models.llama.modeling_llama.LlamaAttention with Llama->DeepseekV2
class DeepseekV2Attention(nn.Module):
    """Multi-headed attention from 'Attention Is All You Need' paper"""

    def __init__(self, config: DeepseekV2Config, layer_idx: Optional[int] = None):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        if layer_idx is None:
            logger.warning_once(
                f"Instantiating {self.__class__.__name__} without passing `layer_idx` is not recommended and will "
                "to errors during the forward call, if caching is used. Please make sure to provide a `layer_idx` "
                "when creating this class."
            )

        self.attention_dropout = config.attention_dropout
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads

        self.max_position_embeddings = config.max_position_embeddings
        self.rope_theta = config.rope_theta
        self.q_lora_rank = config.q_lora_rank
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.kv_lora_rank = config.kv_lora_rank
        self.v_head_dim = config.v_head_dim
        self.qk_nope_head_dim = config.qk_nope_head_dim
        ##Construct both parts at once: content part from Eq. (38) (nope)
        ##and positional part for RoPE from Eq. (39) (rope).
        self.q_head_dim = config.qk_nope_head_dim + config.qk_rope_head_dim

        self.is_causal = True

        if self.q_lora_rank is None:
            self.q_proj = nn.Linear(
                self.hidden_size, self.num_heads * self.q_head_dim, bias=False
            )
        else:
            ##Project hidden_size to q_lora_rank.
            self.q_a_proj = nn.Linear(
                self.hidden_size, config.q_lora_rank, bias=config.attention_bias
            )
            ##Normalize the output of q_a_proj.
            self.q_a_layernorm = DeepseekV2RMSNorm(config.q_lora_rank)
            ##Expand q_lora_rank to num_heads * q_head_dim.
            self.q_b_proj = nn.Linear(
                config.q_lora_rank, self.num_heads * self.q_head_dim, bias=False
            )

        ##Project h_t (hidden_size) once into a concatenation of two vectors.
        ##Part 1 has dimension kv_lora_rank: the latent in Eq. (41).
        ##Part 2 has dimension qk_rope_head_dim: k_t^R for positional encoding in Eq. (43).
        self.kv_a_proj_with_mqa = nn.Linear(
            self.hidden_size,
            config.kv_lora_rank + config.qk_rope_head_dim,
            bias=config.attention_bias,
        )
        self.kv_a_layernorm = DeepseekV2RMSNorm(config.kv_lora_rank)

        ##(self.q_head_dim - self.qk_rope_head_dim) equals qk_nope_head_dim
        ##(content dimension of key, k_t^C). Together with v_head_dim (content
        ##dimension of value, v_t^C), this matches the expansion in Eqs. (42) and (45).
        self.kv_b_proj = nn.Linear(
            config.kv_lora_rank,
            self.num_heads
            * (self.q_head_dim - self.qk_rope_head_dim + self.v_head_dim),
            bias=False,
        )

        self.o_proj = nn.Linear(
            self.num_heads * self.v_head_dim,
            self.hidden_size,
            bias=config.attention_bias,
        )
        self._init_rope()

        self.softmax_scale = self.q_head_dim ** (-0.5)
        if self.config.rope_scaling is not None:
            mscale_all_dim = self.config.rope_scaling.get("mscale_all_dim", 0)
            scaling_factor = self.config.rope_scaling["factor"]
            if mscale_all_dim:
                mscale = yarn_get_mscale(scaling_factor, mscale_all_dim)
                self.softmax_scale = self.softmax_scale * mscale * mscale

        # ----- Precompute kv_b_proj weight split for weight absorption -----
        # Do this once in __init__ to avoid repeated views in forward.
        # This is a zero-copy view: no new parameters and no gradient impact.
        # W_UK [H, qk_nope_head_dim, kv_lora_rank] : latent → k_nope
        # W_UV [H, v_head_dim,       kv_lora_rank] : latent → v
        # (The actual split is performed in forward, after kv_b_proj weights are set.)

        # ----- Latent Eviction Config (MLA KV Cache Compression Research) -----
        # Budget is decided per-sequence via the elbow (knee) of the sorted
        # importance-score curve, ensuring at least `coverage_floor` of total
        # importance mass is retained.  Replaces the old fixed threshold.
        self.latent_eviction = True              # Set True to enable eviction during prefill
        self.latent_eviction_window = 4          # Neighbour radius for redundancy (fallback path only)
        # ---- Adaptive budget: knee detection + coverage floor ----------------
        # keep_k = max( knee_k, cov_k ) where:
        #   knee_k = argmax_k[ C(k) - k/n ]  (elbow of cumulative-mass curve)
        #   cov_k  = min k s.t. C(k) >= coverage_floor
        self.latent_eviction_coverage_floor  = 0.85  # min fraction of importance mass to retain
        self.latent_eviction_min_keep        = 0.30  # hard lower bound on mid-token keep ratio
        self.latent_eviction_max_keep        = 0.98  # hard upper bound (always evict >= 2%)
        # ---- Multi-layer committee scoring ----------------------------------
        # Layers in score_layers each compute importance scores independently.
        # decision_layer averages all committee scores before the final decision.
        # Averaging over 5 layers reduces per-layer noise (early layers are less
        # stable; late layers over-smooth).
        self.latent_eviction_score_layers    = [4, 6, 8, 12, 16]
        self.latent_eviction_decision_layer  = 16   # final aggregation layer (was 6)
        # ---- Soft eviction: Super Tokens ------------------------------------
        # Evicted tokens are NOT discarded; every pool_ratio consecutive evicted
        # tokens are merged into one super token and appended to the cache.
        #   content (latent c): importance-score weighted softmax average
        #   position (k_pe):    uniform average (RoPE phases must stay coherent)
        # cache layout after eviction: [sink | kept_mid | recent] + [super ...]
        self.latent_eviction_pool_ratio       = 4    # n_evicted // pool_ratio = n_super
        self.latent_eviction_pool_temperature = 0.1  # softmax temperature for content pooling
        # Eviction is intentionally restricted to the ONE-SHOT prefill pass. During
        # autoregressive decode the cache is APPEND-ONLY: no scoring, no top-k, no
        # gather/slice. Per-token tensor slicing in decode would force repeated
        # non-contiguous memory copies and tank tokens/s, so it is disabled here.
        self.latent_eviction_prefill_only = True

        # ---- Sink / Recency protection (applied on top of any scoring method) ----
        # Attention sinks: empirically, the first few tokens accumulate disproportionately
        # large attention across layers ("sink" phenomenon). Their L2 norm is often
        # unremarkable, so statistical scoring systematically under-values them.
        # We protect them unconditionally.
        # Recent tokens: the last few tokens in the chunk have only been attended to by
        # themselves (column sum is tiny by construction), so query-aware scoring also
        # under-values them. Protect them unconditionally as well.
        self.latent_eviction_sink_tokens     = 4    # Always keep first N tokens
        self.latent_eviction_recent_tokens   = 16   # Always keep last N tokens
        # Long-sequence guard: full [n_mid, n_mid] scoring matrix is infeasible at
        # 32k+ prefill (32k × 16 heads × fp32 ≈ 68 GB → OOM).
        # Subsample K query rows instead; column-sum becomes an unbiased estimator.
        # Memory: O(K × n) vs O(n²).  32k @ K=512 ≈ 1 GB;  128k @ K=512 ≈ 4 GB.
        # Lower K to 128–256 if GPU memory is tight; higher K for less rank noise.
        self.latent_eviction_score_queries   = 512  # Max query rows used for scoring
        # ---- Eviction mode selector -----------------------------------------
        # "committee" : multi-layer committee scoring + soft eviction (default)
        # "streaming" : StreamingLLM — first n_sink + recent window
        # "h2o"       : Heavy-Hitter Oracle — per-layer attention-score ranking
        self.latent_eviction_mode               = "committee"
        self.latent_eviction_keep_ratio         = 0.50  # target keep fraction (streaming/h2o)
        self.latent_eviction_h2o_recent_ratio   = 0.10  # h2o: recent tokens always kept
        # Experiment-only controls.  They are inert unless explicitly configured.
        # ``target_cache_size`` is the requested *physical* post-prefill length,
        # including any super tokens.
        self.latent_eviction_target_cache_size = None
        self.latent_eviction_tail_lambda = 0.0
        self.latent_eviction_tail_window = self.latent_eviction_score_queries
        self.latent_eviction_rope_complete_score = False
        self.latent_eviction_query_sampling = "random"
        self.latent_eviction_committee_aggregation = "raw_mean"
        self.latent_eviction_effective_support_router = False
        self.latent_eviction_collect_budget_diagnostics = False
        self._latent_importance_observer = None
        self._latent_last_eviction_stats = None
        # -----------------------------------------------------------------------


##Initialize the rotary position embedding (RoPE) module based on model config.
##Attention is order-agnostic by itself, so position encoding is required.
    def _init_rope(self):
        if self.config.rope_scaling is None:
            self.rotary_emb = DeepseekV2RotaryEmbedding(
                self.qk_rope_head_dim,
                max_position_embeddings=self.max_position_embeddings,
                base=self.rope_theta,
            )
        else:
            scaling_type = self.config.rope_scaling["type"]
            scaling_factor = self.config.rope_scaling["factor"]
            if scaling_type == "linear":
                self.rotary_emb = DeepseekV2LinearScalingRotaryEmbedding(
                    self.qk_rope_head_dim,
                    max_position_embeddings=self.max_position_embeddings,
                    scaling_factor=scaling_factor,
                    base=self.rope_theta,
                )
            elif scaling_type == "dynamic":
                self.rotary_emb = DeepseekV2DynamicNTKScalingRotaryEmbedding(
                    self.qk_rope_head_dim,
                    max_position_embeddings=self.max_position_embeddings,
                    scaling_factor=scaling_factor,
                    base=self.rope_theta,
                )
            elif scaling_type == "yarn":
                kwargs = {
                    key: self.config.rope_scaling[key]
                    for key in [
                        "original_max_position_embeddings",
                        "beta_fast",
                        "beta_slow",
                        "mscale",
                        "mscale_all_dim",
                    ]
                    if key in self.config.rope_scaling
                }
                self.rotary_emb = DeepseekV2YarnRotaryEmbedding(
                    self.qk_rope_head_dim,
                    max_position_embeddings=self.max_position_embeddings,
                    scaling_factor=scaling_factor,
                    base=self.rope_theta,
                    **kwargs,
                )
            else:
                raise ValueError(f"Unknown RoPE scaling type {scaling_type}")

    def _shape(self, tensor: torch.Tensor, seq_len: int, bsz: int):
        return (
            tensor.view(bsz, seq_len, self.num_heads, self.v_head_dim)
            .transpose(1, 2)
            .contiguous()
        )

    @staticmethod
    def _adaptive_budget_diagnostics(
        info_mid: torch.Tensor,
        coverage_floor: float,
        min_keep: float,
        max_keep: float,
        include_curve: bool = True,
    ) -> dict:
        """Return the exact knee/coverage decision and auditable diagnostics."""
        if info_mid.ndim != 2 or info_mid.shape[1] < 1:
            raise ValueError("info_mid must have shape [batch, positive_tokens]")
        n = info_mid.shape[1]
        device = info_mid.device
        scores = info_mid.float()
        scores = scores - scores.min(dim=-1, keepdim=True).values
        totals = scores.sum(dim=-1, keepdim=True)
        mass = scores / totals.clamp(min=1e-6)
        sorted_mass = mass.sort(dim=-1, descending=True).values
        cumsum = sorted_mass.cumsum(dim=-1)
        x = torch.arange(1, n + 1, device=device, dtype=torch.float32) / n
        dist = cumsum - x.unsqueeze(0)
        knee_per_sequence = dist.argmax(dim=-1) + 1
        coverage_per_sequence = (
            (cumsum >= coverage_floor).long().argmax(dim=-1) + 1
        )
        knee_k = int(knee_per_sequence.max().item())
        coverage_k = int(coverage_per_sequence.max().item())
        unclamped = max(knee_k, coverage_k)
        minimum = max(1, int(n * min_keep))
        maximum = max(1, int(n * max_keep))
        keep_k = min(max(unclamped, minimum), maximum)
        active_clamp = "min" if keep_k > unclamped else "max" if keep_k < unclamped else "none"
        mass_cpu = sorted_mass.detach().cpu() if include_curve else None
        cumsum_cpu = cumsum.detach().cpu() if include_curve else None
        return {
            "eligible_mid_tokens": int(n),
            "coverage_floor": float(coverage_floor),
            "min_keep_ratio": float(min_keep),
            "max_keep_ratio": float(max_keep),
            "knee_k": knee_k,
            "coverage_k": coverage_k,
            "unclamped_keep": int(unclamped),
            "min_keep_tokens": int(minimum),
            "max_keep_tokens": int(maximum),
            "keep_k": int(keep_k),
            "active_clamp": active_clamp,
            "zero_score_mass": bool((totals <= 0).any().item()),
            "normalized_score_mass": (
                None if mass_cpu is None else
                mass_cpu[0].tolist() if mass_cpu.shape[0] == 1 else mass_cpu.tolist()
            ),
            "cumulative_score_mass": (
                None if cumsum_cpu is None else
                cumsum_cpu[0].tolist()
                if cumsum_cpu.shape[0] == 1 else cumsum_cpu.tolist()
            ),
            "knee_per_sequence": knee_per_sequence.detach().cpu().tolist(),
            "coverage_per_sequence": coverage_per_sequence.detach().cpu().tolist(),
        }

    @staticmethod
    def _adaptive_budget(
        info_mid: torch.Tensor,
        coverage_floor: float,
        min_keep: float,
        max_keep: float,
    ) -> int:
        """
        Adaptive keep-k via elbow (knee) detection on the cumulative-mass curve.

        Algorithm
        ---------
        1. Shift info_mid to >= 0 and normalise to a probability mass distribution.
        2. Sort descending; form the concave cumulative-mass curve C(k), k = 1..n.
        3. Knee = argmax_k [ C(k) - k/n ].
           Geometry: the point on the curve furthest above the diagonal (0,0)->(1,1).
           · Concentrated distributions -> knee is early   (aggressive eviction)
           · Flat distributions         -> knee is central (moderate eviction)
        4. Coverage floor: smallest k_cov s.t. C(k_cov) >= coverage_floor.
        5. keep_k = max(knee_k, k_cov) -- adapts to content, never below the floor.
        6. Clamp to [min_keep, max_keep] x n_mid.

        Why max(knee, coverage_floor)?
          For near-uniform importance, cumsum is almost linear and the knee lands
          around n/2, which would evict too much.  The coverage floor of 0.90
          correctly prevents this and keeps enough tokens.
        """
        return int(DeepseekV2Attention._adaptive_budget_diagnostics(
            info_mid,
            coverage_floor=coverage_floor,
            min_keep=min_keep,
            max_keep=max_keep,
            include_curve=False,
        )["keep_k"])

    @staticmethod
    def _original_keep_for_physical_target(
        seq_len: int,
        target: int,
        protected: int,
        pool_ratio: int,
    ) -> int:
        """Find the original-token count yielding an exact physical cache size."""
        protected = min(seq_len, max(0, int(protected)))
        if not protected <= target <= seq_len:
            raise ValueError(
                f"Cannot realize physical target {target} for sequence {seq_len} "
                f"with {protected} protected tokens."
            )
        if pool_ratio <= 0:
            return int(target)
        for original in range(protected, seq_len + 1):
            if original + (seq_len - original) // pool_ratio == target:
                return original
        raise ValueError(
            f"Cannot realize physical target {target} for sequence {seq_len} "
            f"with pool_ratio={pool_ratio}."
        )

    def _compute_importance_scores(
        self,
        compressed_kv: torch.Tensor,
        q_abs: Optional[torch.Tensor] = None,
        W_UV: Optional[torch.Tensor] = None,
        q_pe: Optional[torch.Tensor] = None,
        cached_kpe: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        """
        Compute query-aware × value-aware importance scores for mid tokens.

        Called once per committee layer.  Results are accumulated and averaged
        by the decision layer before _compute_keep_indices is invoked.

        Returns info_mid [B, n_mid], or None if there are no mid tokens.
        """
        bsz, seq_len, R = compressed_kv.shape
        device = compressed_kv.device

        n_sink   = min(self.latent_eviction_sink_tokens,   seq_len)
        n_recent = min(self.latent_eviction_recent_tokens, max(0, seq_len - n_sink))
        n_mid    = seq_len - n_sink - n_recent

        if n_mid <= 0:
            return None

        mid_latent = compressed_kv[:, n_sink : seq_len - n_recent, :]  # [B, n_mid, R]

        val_norm = None
        if W_UV is not None:
            val_proj = torch.einsum("bnr,hdr->bhnd", mid_latent, W_UV).float()
            val_norm = val_proj.norm(dim=-1).mean(dim=1)              # [B, n_mid]
            v_mean   = val_norm.mean(dim=-1, keepdim=True).clamp(min=1e-6)
            val_norm = val_norm / v_mean

        if q_abs is not None:
            q_mid = q_abs[:, :, n_sink : seq_len - n_recent, :]
            K = min(self.latent_eviction_score_queries, n_mid)

            if K < n_mid:
                observer = getattr(self, "_latent_importance_observer", None)
                cache_key = (n_mid, K)
                sampling = getattr(self, "latent_eviction_query_sampling", "random")
                if sampling == "stratified":
                    sample_pos = _stratified_query_positions(n_mid, K, device)
                elif observer is not None and self.layer_idx in observer["layers"]:
                    if cache_key not in observer["sample_positions"]:
                        generator = torch.Generator(device="cpu")
                        generator.manual_seed(int(observer["seed"]) + n_mid * 1009 + K)
                        observer["sample_positions"][cache_key] = (
                            torch.randperm(n_mid, generator=generator)[:K].sort().values
                        )
                    sample_pos = observer["sample_positions"][cache_key].to(device)
                else:
                    sample_pos = torch.randperm(n_mid, device=device)[:K].sort().values
                q_scored    = q_mid[:, :, sample_pos, :]
                causal_mask = (torch.arange(n_mid, device=device).unsqueeze(0)
                               > sample_pos.unsqueeze(1))
            else:
                sample_pos = torch.arange(n_mid, device=device)
                q_scored    = q_mid
                causal_mask = ~torch.tril(
                    torch.ones(n_mid, n_mid, device=device, dtype=torch.bool))

            attn_logits = torch.matmul(
                q_scored, mid_latent.unsqueeze(1).transpose(-1, -2)
            )
            if getattr(self, "latent_eviction_rope_complete_score", False):
                if q_pe is None or cached_kpe is None:
                    raise ValueError("RoPE-complete scoring requires q_pe and cached_kpe")
                q_pe_mid = q_pe[:, :, n_sink : seq_len - n_recent, :]
                q_pe_scored = q_pe_mid[:, :, sample_pos, :]
                mid_kpe = cached_kpe[:, :, n_sink : seq_len - n_recent, :]
                attn_logits = attn_logits + torch.matmul(
                    q_pe_scored, mid_kpe.transpose(-1, -2)
                )
            attn_logits = attn_logits * self.softmax_scale
            attn_logits = attn_logits.masked_fill(causal_mask[None, None], float("-inf"))
            attn_probs  = torch.softmax(attn_logits, dim=-1, dtype=torch.float32)
            col_sum     = attn_probs.sum(dim=2)                        # [B, H, n_mid]

            observer = getattr(self, "_latent_importance_observer", None)
            observer_components = None
            if observer is not None and self.layer_idx in observer["layers"]:
                observer_components = _visibility_observer_components(
                    attn_probs, val_norm, causal_mask
                )

            if val_norm is not None:
                info_mid = (col_sum * val_norm.unsqueeze(1)).mean(dim=1)
            else:
                info_mid = col_sum.mean(dim=1)
        else:
            info_stat = compute_latent_info_score(compressed_kv, window=self.latent_eviction_window)
            info_mid  = info_stat[:, n_sink : seq_len - n_recent].float()
            if val_norm is not None:
                info_mid = info_mid * val_norm

        observer = getattr(self, "_latent_importance_observer", None)
        if observer is not None and self.layer_idx in observer["layers"]:
            callback = observer.get("callback")
            if callback is not None:
                callback({
                    "layer_idx": int(self.layer_idx),
                    "scores": info_mid.detach().float().cpu(),
                    "attention_mass": (
                        observer_components["attention_mass"].detach().float().cpu()
                        if q_abs is not None else None
                    ),
                    "value_norm": (
                        observer_components["value_norm"].detach().float().cpu()
                        if q_abs is not None else None
                    ),
                    "eligibility": (
                        observer_components["eligibility"].detach().cpu()
                        if q_abs is not None else None
                    ),
                    "sample_positions": (
                        sample_pos.detach().cpu()
                        if q_abs is not None
                        else torch.empty(0, dtype=torch.long)
                    ),
                    "seq_len": int(seq_len),
                    "n_sink": int(n_sink),
                    "n_recent": int(n_recent),
                })

        return info_mid                                                # [B, n_mid]

    @staticmethod
    def _make_super_tokens(
        cached_latent:    torch.Tensor,   # [B, 1, seq_len, R]
        cached_kpe:       torch.Tensor,   # [B, 1, seq_len, kpe_dim]
        keep_indices:     torch.Tensor,   # [B, keep_k]  absolute positions
        info_mid:         torch.Tensor,   # [B, n_mid]
        n_sink:           int,
        n_recent:         int,
        pool_ratio:       int,
        pool_temperature: float,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        Soft eviction: merge evicted mid tokens into super tokens via pooling.

        Content (latent c): importance-score weighted softmax average per chunk.
        Position (k_pe):    uniform average (RoPE phases cannot be importance-
                            weighted without distorting position encoding).

        Returns (super_c, super_kpe) each [B, 1, n_super, dim], or (None, None).
        """
        B, _, seq_len, R  = cached_latent.shape
        kpe_dim            = cached_kpe.shape[-1]
        n_mid              = seq_len - n_sink - n_recent

        if n_mid <= 0 or pool_ratio <= 0:
            return None, None

        dev       = cached_latent.device
        keep_indices = keep_indices.to(dev)
        info_mid = info_mid.to(dev)
        mid_range = torch.arange(n_sink, seq_len - n_recent, device=dev)  # [n_mid]

        is_kept = torch.zeros(seq_len, dtype=torch.bool, device=dev)
        is_kept[keep_indices[0]] = True                                # batch-1 inference

        evicted_mask = ~is_kept[mid_range]                             # [n_mid] bool
        evicted_abs  = mid_range[evicted_mask]                         # [n_evicted]
        n_evicted    = evicted_abs.shape[0]

        n_super = n_evicted // pool_ratio
        if n_super == 0:
            return None, None

        n_use           = n_super * pool_ratio
        evicted_abs_use = evicted_abs[:n_use]                          # [n_use]

        ev_c   = cached_latent[:, :, evicted_abs_use, :]               # [B, 1, n_use, R]
        ev_kpe = cached_kpe[:, :, evicted_abs_use, :]                  # [B, 1, n_use, kpe_dim]

        ev_mid_rel = evicted_abs_use - n_sink                          # [n_use] → mid-relative
        ev_scores  = info_mid[:, ev_mid_rel]                           # [B, n_use]

        c_chunks     = ev_c.squeeze(1).view(B, n_super, pool_ratio, R)
        kpe_chunks   = ev_kpe.squeeze(1).view(B, n_super, pool_ratio, kpe_dim)
        score_chunks = ev_scores.view(B, n_super, pool_ratio)

        # Importance-weighted content pooling
        weights  = torch.softmax(score_chunks / max(pool_temperature, 1e-4), dim=-1)
        super_c  = (c_chunks * weights.unsqueeze(-1)).sum(dim=2).unsqueeze(1)

        # Uniform position pooling (preserve spatial locality)
        super_kpe = kpe_chunks.mean(dim=2).unsqueeze(1)

        return super_c.to(cached_latent.dtype), super_kpe.to(cached_kpe.dtype)

    def _effective_support_keep_indices(
        self,
        compressed_kv: torch.Tensor,
        global_info: torch.Tensor,
        tail_full: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, dict]:
        """Route original-token slots between tail and global scores."""
        bsz, seq_len, _ = compressed_kv.shape
        if bsz != 1:
            raise ValueError("effective-support routing requires batch size 1")

        n_sink = min(self.latent_eviction_sink_tokens, seq_len)
        n_recent = min(
            self.latent_eviction_recent_tokens, max(0, seq_len - n_sink)
        )
        n_mid = seq_len - n_sink - n_recent
        if global_info.shape != (1, n_mid) or tail_full.shape != (1, seq_len):
            raise ValueError("router scores do not match the eligible token region")

        target = getattr(self, "latent_eviction_target_cache_size", None)
        if target is None:
            if getattr(self, "latent_eviction_collect_budget_diagnostics", False):
                budget_diagnostics = self._adaptive_budget_diagnostics(
                    global_info,
                    coverage_floor=self.latent_eviction_coverage_floor,
                    min_keep=self.latent_eviction_min_keep,
                    max_keep=self.latent_eviction_max_keep,
                )
                n_mid_keep = int(budget_diagnostics["keep_k"])
            else:
                budget_diagnostics = None
                n_mid_keep = self._adaptive_budget(
                    global_info,
                    coverage_floor=self.latent_eviction_coverage_floor,
                    min_keep=self.latent_eviction_min_keep,
                    max_keep=self.latent_eviction_max_keep,
                )
        else:
            original_keep = DeepseekV2Attention._original_keep_for_physical_target(
                seq_len=seq_len,
                target=int(target),
                protected=n_sink + n_recent,
                pool_ratio=int(self.latent_eviction_pool_ratio),
            )
            n_mid_keep = original_keep - n_sink - n_recent
            budget_diagnostics = {
                "mode": "fixed_physical_target",
                "target_cache_entries": int(target),
                "keep_k": int(n_mid_keep),
            }
        state = getattr(self, "_latent_experiment_state", None)
        if state is not None and budget_diagnostics is not None:
            state["adaptive_budget"] = dict(budget_diagnostics)

        tail_mid = tail_full[:, n_sink : seq_len - n_recent]
        if n_mid_keep >= n_mid:
            keep_indices = torch.arange(
                seq_len, device=compressed_kv.device
            ).unsqueeze(0)
            return keep_indices, global_info.float(), {
                "eligible_mid_tokens": int(n_mid),
                "original_mid_keep": int(n_mid),
                "effective_support": float(n_mid),
                "normalized_entropy": 0.0 if n_mid <= 1 else 1.0,
                "alpha": 0.0,
                "tail_quota": 0,
                "global_quota": int(n_mid),
                "pre_dedup_overlap": 0,
                "numerical_fallback": False,
                "bypassed": True,
            }

        alpha, effective_support, tail_quota = _effective_support_route(
            tail_mid, n_mid_keep
        )
        fixed_fraction = getattr(self, "latent_eviction_fixed_tail_fraction", None)
        if fixed_fraction is not None:
            tail_quota = min(n_mid_keep, int(math.floor(n_mid_keep * fixed_fraction + 0.5)))
            alpha = tail_quota / n_mid_keep if n_mid_keep else 0.0
        relative_keep = _quota_select_indices(
            tail_mid, global_info, tail_quota, n_mid_keep
        )
        mid_keep = relative_keep + n_sink
        sink_idx = torch.arange(n_sink, device=compressed_kv.device).unsqueeze(0)
        recent_idx = torch.arange(
            seq_len - n_recent, seq_len, device=compressed_kv.device
        ).unsqueeze(0)
        keep_indices = torch.cat([sink_idx, mid_keep, recent_idx], dim=1)
        keep_indices = keep_indices.sort(dim=-1).values

        global_quota = n_mid_keep - tail_quota
        tail_top = torch.argsort(
            tail_mid[0], descending=True, stable=True
        )[:tail_quota]
        global_top = torch.argsort(
            global_info[0], descending=True, stable=True
        )[:global_quota]
        overlap = len(set(tail_top.tolist()).intersection(global_top.tolist()))
        pool_scores = (
            alpha * _percentile_rank(tail_mid)
            + (1.0 - alpha) * _percentile_rank(global_info)
        )
        normalized_entropy = (
            math.log(effective_support) / math.log(n_mid) if n_mid > 1 else 0.0
        )
        return keep_indices, pool_scores, {
            "eligible_mid_tokens": int(n_mid),
            "original_mid_keep": int(n_mid_keep),
            "effective_support": float(effective_support),
            "normalized_entropy": float(normalized_entropy),
            "alpha": float(alpha),
            "tail_quota": int(tail_quota),
            "global_quota": int(global_quota),
            "pre_dedup_overlap": int(overlap),
            "numerical_fallback": bool(float(tail_mid.sum().item()) == 0.0),
            "bypassed": False,
        }


                                               # [B, S]



    def _compute_keep_indices(
        self,
        compressed_kv: torch.Tensor,
        aggregated_info_mid: torch.Tensor,   # [B, n_mid] - averaged over committee layers
    ) -> torch.Tensor:
        """Adaptive budget from multi-layer committee scores.

        Receives pre-computed importance scores (averaged over all committee layers)
        and returns the token indices to keep.

                Budget decision: knee detection plus coverage lower bound.
                    - knee_k = argmax_k[ C(k) - k/n ]   (furthest point above the diagonal)
          · cov_k  = min k s.t. C(k) >= latent_eviction_coverage_floor
          · keep_k = max(knee_k, cov_k)

                Always protected:
                    - first latent_eviction_sink_tokens tokens (attention sinks)
                    - last latent_eviction_recent_tokens tokens (recency bias)

        Args:
            compressed_kv       : [B, S, kv_lora_rank] normalized latent
            aggregated_info_mid : [B, n_mid] multi-layer averaged importance scores

        Returns:
            keep_indices  : [B, keep_k] in ascending temporal order
        """
        bsz, seq_len, R = compressed_kv.shape
        device = compressed_kv.device

        # Sink/recency protected boundaries.
        n_sink   = min(self.latent_eviction_sink_tokens,   seq_len)
        n_recent = min(self.latent_eviction_recent_tokens, max(0, seq_len - n_sink))
        n_mid    = seq_len - n_sink - n_recent

        if n_mid <= 0:
            keep_idx = torch.arange(seq_len, device=device).unsqueeze(0).expand(bsz, -1).clone()
            logger.debug(
                f"Latent eviction [layer {self.layer_idx}]: "
                f"chunk={seq_len}, no eviction needed (mid={n_mid})"
            )
            return keep_idx

        target = getattr(self, "latent_eviction_target_cache_size", None)
        if target is None:
            # Adaptive budget using committee-aggregated importance scores.
            if getattr(self, "latent_eviction_collect_budget_diagnostics", False):
                budget_diagnostics = self._adaptive_budget_diagnostics(
                    aggregated_info_mid,
                    coverage_floor = self.latent_eviction_coverage_floor,
                    min_keep       = self.latent_eviction_min_keep,
                    max_keep       = self.latent_eviction_max_keep,
                )
                n_mid_keep = int(budget_diagnostics["keep_k"])
            else:
                budget_diagnostics = None
                n_mid_keep = self._adaptive_budget(
                    aggregated_info_mid,
                    coverage_floor = self.latent_eviction_coverage_floor,
                    min_keep       = self.latent_eviction_min_keep,
                    max_keep       = self.latent_eviction_max_keep,
                )
        else:
            protected = n_sink + n_recent
            original_keep = self._original_keep_for_physical_target(
                seq_len=seq_len,
                target=int(target),
                protected=protected,
                pool_ratio=int(getattr(self, "latent_eviction_pool_ratio", 0)),
            )
            n_mid_keep = original_keep - protected
            budget_diagnostics = {
                "mode": "fixed_physical_target",
                "target_cache_entries": int(target),
                "keep_k": int(n_mid_keep),
            }
        state = getattr(self, "_latent_experiment_state", None)
        if state is not None and budget_diagnostics is not None:
            state["adaptive_budget"] = dict(budget_diagnostics)

        if n_mid_keep >= n_mid:
            keep_idx = torch.arange(seq_len, device=device).unsqueeze(0).expand(bsz, -1).clone()
            logger.debug(
                f"Latent eviction [layer {self.layer_idx}]: "
                f"chunk={seq_len}, no eviction (n_mid_keep={n_mid_keep} >= n_mid={n_mid})"
            )
            return keep_idx

        # Top-k select mid segment and concatenate sink + mid + recent.
        mid_order    = aggregated_info_mid.argsort(dim=-1, descending=True)[:, :n_mid_keep]
        mid_keep_idx = (mid_order + n_sink).sort(dim=-1).values

        sink_idx   = torch.arange(n_sink,              device=device).unsqueeze(0).expand(bsz, -1)
        recent_idx = torch.arange(seq_len - n_recent, seq_len, device=device).unsqueeze(0).expand(bsz, -1)
        keep_idx   = torch.cat([sink_idx, mid_keep_idx, recent_idx], dim=1).sort(dim=-1).values

        evicted = seq_len - keep_idx.shape[1]
        logger.debug(
            f"Latent eviction [layer {self.layer_idx}] (multi-layer committee): "
            f"chunk={seq_len}, sink={n_sink}, recent={n_recent}, "
            f"mid_kept={n_mid_keep}/{n_mid}, evicted={evicted} ({evicted/seq_len*100:.1f}%)"
        )
        return keep_idx

    # ------------------------------------------------------------------
    # Alternative eviction modes (streaming / h2o)
    # ------------------------------------------------------------------

    def _streaming_keep_indices(
        self, seq_len: int, device: torch.device
    ) -> Optional[torch.Tensor]:
        """
        StreamingLLM keep-index set: first n_sink (attention sinks) +
        last window_size (recent) tokens.  Returns a 1-D sorted index
        tensor of shape [n_keep], or None if no eviction is needed.
        keep_ratio is read from self.latent_eviction_keep_ratio.
        """
        n_sink = min(self.latent_eviction_sink_tokens, seq_len)
        target = getattr(self, "latent_eviction_target_cache_size", None)
        keep_ratio = getattr(self, 'latent_eviction_keep_ratio', 0.50)
        n_keep = int(target) if target is not None else max(n_sink + 1, int(seq_len * keep_ratio))
        if n_keep >= seq_len:
            return None
        window = max(1, n_keep - n_sink)
        sink_idx   = torch.arange(n_sink,              device=device)
        recent_idx = torch.arange(seq_len - window, seq_len, device=device)
        return torch.cat([sink_idx, recent_idx])   # already sorted

    def _compute_observation_window_importance(
        self,
        q_abs:         torch.Tensor,   # [B, H, q_len, kv_lora_rank]
        q_pe:          torch.Tensor,   # [B, H, q_len, qk_rope_head_dim]
        cached_latent: torch.Tensor,   # [B, 1, S, kv_lora_rank]
        cached_kpe:    torch.Tensor,   # [B, 1, S, qk_rope_head_dim]
        window_queries: Optional[int] = None,
    ) -> torch.Tensor:
        """Return exact MLA attention importance from the final query rows."""
        max_q = (
            getattr(self, 'latent_eviction_score_queries', 512)
            if window_queries is None
            else window_queries
        )
        if isinstance(max_q, bool) or not isinstance(max_q, int) or max_q <= 0:
            raise ValueError("window_queries must be a positive integer")

        S = cached_latent.shape[2]
        q_len = q_abs.shape[2]
        if q_len > max_q:
            q_start = q_len - max_q
            q_abs_s = q_abs[:, :, q_start:, :]
            q_pe_s = q_pe[:, :, q_start:, :]
        else:
            q_start = 0
            q_abs_s = q_abs
            q_pe_s = q_pe

        # Attention logits [B, H, n_q, S]
        content = torch.matmul(q_abs_s, cached_latent.transpose(-1, -2))
        rope = torch.matmul(q_pe_s, cached_kpe.transpose(-1, -2))
        scores = (content + rope) * self.softmax_scale

        # Causal mask: query at global position (q_start + i) can only attend
        # to keys 0 .. (q_start + i).
        n_q = q_abs_s.shape[2]
        row_pos = torch.arange(q_start, q_start + n_q,
                               device=scores.device).unsqueeze(1)   # [n_q, 1]
        col_pos = torch.arange(S, device=scores.device).unsqueeze(0)  # [1, S]
        causal_mask = torch.where(
            col_pos > row_pos,
            torch.full((1,), float('-inf'), device=scores.device, dtype=scores.dtype),
            torch.zeros((1,),               device=scores.device, dtype=scores.dtype),
        )
        scores = scores + causal_mask.unsqueeze(0).unsqueeze(0)

        # Softmax → sum over query positions → mean over heads → [B, S]
        attn_w = torch.softmax(scores.float(), dim=-1).to(q_abs.dtype)
        return attn_w.sum(dim=2).mean(dim=1)

    def _compute_prompt_wide_importance(
        self,
        q_abs:         torch.Tensor,
        q_pe:          torch.Tensor,
        cached_latent: torch.Tensor,
        cached_kpe:    torch.Tensor,
    ) -> torch.Tensor:
        """Return H2O-style attention mass from stratified prompt-wide queries."""
        max_q = getattr(self, 'latent_eviction_score_queries', 512)
        if isinstance(max_q, bool) or not isinstance(max_q, int) or max_q <= 0:
            raise ValueError("latent_eviction_score_queries must be a positive integer")

        S = cached_latent.shape[2]
        positions = _stratified_query_positions(q_abs.shape[2], max_q, q_abs.device)
        q_abs_s = q_abs.index_select(2, positions)
        q_pe_s = q_pe.index_select(2, positions)
        scores = (
            torch.matmul(q_abs_s, cached_latent.transpose(-1, -2))
            + torch.matmul(q_pe_s, cached_kpe.transpose(-1, -2))
        ) * self.softmax_scale

        col_pos = torch.arange(S, device=scores.device).unsqueeze(0)
        causal_mask = col_pos > positions.unsqueeze(1)
        scores = scores.masked_fill(
            causal_mask.unsqueeze(0).unsqueeze(0), float('-inf')
        )
        attn_w = torch.softmax(scores.float(), dim=-1).to(q_abs.dtype)
        return attn_w.sum(dim=2).mean(dim=1)

    def _observation_window_keep_indices(
        self,
        q_abs:         torch.Tensor,   # [B, H, q_len, kv_lora_rank]
        q_pe:          torch.Tensor,   # [B, H, q_len, qk_rope_head_dim]
        cached_latent: torch.Tensor,   # [B, 1, S, kv_lora_rank]
        cached_kpe:    torch.Tensor,   # [B, 1, S, qk_rope_head_dim]
    ) -> Optional[torch.Tensor]:
        """
        MLA-adapted SnapKV observation-window keep-index set.

        Accumulates attention weights from at most the final
        ``latent_eviction_score_queries`` query rows, then keeps the highest
        scoring tokens plus a recent window. Content scores are evaluated by
        weight absorption directly against MLA latents; no persistent expanded
        MHA K/V cache is materialized.

        Returns a 1-D sorted index tensor [n_keep] or None.
        """
        S = cached_latent.shape[2]
        target = getattr(self, "latent_eviction_target_cache_size", None)
        keep_ratio   = getattr(self, 'latent_eviction_keep_ratio', 0.50)
        recent_ratio = getattr(self, 'latent_eviction_h2o_recent_ratio', 0.10)
        n_keep   = int(target) if target is not None else max(2, int(S * keep_ratio))
        n_recent = max(1, int(S * recent_ratio))
        n_recent = min(n_recent, n_keep - 1)
        if n_keep >= S:
            return None

        importance = self._compute_observation_window_importance(
            q_abs, q_pe, cached_latent, cached_kpe
        )
        importance = importance[0] if importance.shape[0] > 1 else importance.squeeze(0)
        importance = importance.clone()

        kernel = getattr(self, "latent_eviction_score_smoothing_kernel", 1)
        if kernel > 1:
            # Pool only candidate-prefix scores; protected recent entries must
            # not leak into neighboring scores through the smoothing window.
            prefix = importance[:-n_recent].view(1, 1, -1)
            importance[:-n_recent] = F.avg_pool1d(
                prefix, kernel_size=kernel, stride=1, padding=kernel // 2,
            ).flatten()

        # Protect recent tokens from being evicted
        importance[-n_recent:] = float('inf')

        _, keep_idx = importance.topk(n_keep)
        return keep_idx.sort().values   # maintain positional order

    def _h2o_keep_indices(
        self,
        q_abs:         torch.Tensor,
        q_pe:          torch.Tensor,
        cached_latent: torch.Tensor,
        cached_kpe:    torch.Tensor,
    ) -> Optional[torch.Tensor]:
        """Keep prompt-wide MLA heavy hitters plus the protected recent window."""
        S = cached_latent.shape[2]
        target = getattr(self, "latent_eviction_target_cache_size", None)
        keep_ratio = getattr(self, 'latent_eviction_keep_ratio', 0.50)
        recent_ratio = getattr(self, 'latent_eviction_h2o_recent_ratio', 0.10)
        n_keep = int(target) if target is not None else max(2, int(S * keep_ratio))
        if n_keep >= S:
            return None
        n_recent = min(max(1, int(S * recent_ratio)), n_keep - 1)

        importance = self._compute_prompt_wide_importance(
            q_abs, q_pe, cached_latent, cached_kpe
        ).squeeze(0).clone()
        importance[-n_recent:] = float('inf')
        return importance.topk(n_keep).indices.sort().values

    def _fuse_committee_with_tail_scores(
        self,
        committee_info: torch.Tensor,
        q_abs: torch.Tensor,
        q_pe: torch.Tensor,
        cached_latent: torch.Tensor,
        cached_kpe: torch.Tensor,
        n_sink: int,
        n_recent: int,
    ) -> torch.Tensor:
        """Fuse committee ranks with exact final-window attention ranks."""
        tail_lambda = float(getattr(self, "latent_eviction_tail_lambda", 0.0))
        if tail_lambda <= 0.0:
            return committee_info
        if committee_info.shape[0] != 1:
            raise ValueError(
                "tail-hybrid smoke policies require batch size 1"
            )

        tail_full = self._compute_observation_window_importance(
            q_abs,
            q_pe,
            cached_latent,
            cached_kpe,
            window_queries=int(self.latent_eviction_tail_window),
        )
        # Decision-grade runs use batch size one.  Match the existing SnapKV
        # selector's batch-0 semantics explicitly rather than changing them.
        tail_mid = tail_full[:1, n_sink:q_abs.shape[2] - n_recent]
        return _rank_fuse_scores(committee_info, tail_mid, tail_lambda)

    def _record_eviction_stats(self, **record):
        """Store lightweight experiment metadata without retaining GPU tensors."""
        clean = {key: int(value) if isinstance(value, (int, bool)) else value
                 for key, value in record.items()}
        clean.setdefault("layer_idx", int(self.layer_idx))
        tail_lambda = float(getattr(self, "latent_eviction_tail_lambda", 0.0))
        clean.setdefault("tail_lambda", tail_lambda)
        clean.setdefault(
            "tail_window_queries",
            int(getattr(self, "latent_eviction_tail_window", 512)),
        )
        clean.setdefault(
            "tail_fusion",
            (
                "effective_support_quota"
                if getattr(self, "latent_eviction_effective_support_router", False)
                else "percentile_rank" if tail_lambda > 0.0 else "disabled"
            ),
        )
        self._latent_last_eviction_stats = clean
        state = getattr(self, "_latent_experiment_state", None)
        if state is not None:
            state["per_layer"][int(clean["layer_idx"])] = dict(clean)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Cache] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        **kwargs,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        """
        Weight-Absorption MLA Forward — stores compressed latent in KV cache.

        Cache layout (per layer):
            key_cache   [B, 1, S, kv_lora_rank]     ← kv_a_layernorm(c_t^{KV})
            value_cache [B, 1, S, qk_rope_head_dim]  ← RoPE-encoded k_t^R

        Attention via weight absorption (no K/V expansion at inference time):
            content_score = q_absorbed @ cached_latent^T
            where q_absorbed = einsum(q_nope, W_UK)    derivation:
              q_nope^T k_nope = q_nope^T (W_UK c) = (W_UK^T q_nope)^T c

            rope_score = q_pe @ cached_kpe^T

            output = einsum(attn @ cached_latent, W_UV)

        Memory: 576 floats/token vs 4096 (expanded K/V) — ~7× smaller per layer.
        """
        if "padding_mask" in kwargs:
            warnings.warn(
                "Passing `padding_mask` is deprecated and will be removed in v4.37. "
                "Please make sure use `attention_mask` instead."
            )
        bsz, q_len, _ = hidden_states.size()

        # ── Query projection ───────────────────────────────────────────────
        if self.q_lora_rank is None:
            q = self.q_proj(hidden_states)
        else:
            q = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(hidden_states)))
        q = q.view(bsz, q_len, self.num_heads, self.q_head_dim).transpose(1, 2)
        q_nope, q_pe = torch.split(q, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
        # q_nope : [B, H, q_len, qk_nope_head_dim]
        # q_pe   : [B, H, q_len, qk_rope_head_dim]

        # ── KV compression → latent + k_pe ────────────────────────────────
        raw = self.kv_a_proj_with_mqa(hidden_states)
        c_kv, k_pe_raw = torch.split(raw, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        c_kv_normed = self.kv_a_layernorm(c_kv)                       # [B, q_len, kv_lora_rank]
        k_pe = k_pe_raw.view(bsz, q_len, 1, self.qk_rope_head_dim).transpose(1, 2)
        # k_pe : [B, 1, q_len, qk_rope_head_dim]

        # ── kv_seq_len & RoPE ──────────────────────────────────────────────
        if self.layer_idx is None and past_key_value is not None:
            raise ValueError(
                f"The cache structure has changed since version v4.36. If you are using "
                f"{self.__class__.__name__} for auto-regressive decoding with k/v caching, "
                "please make sure to initialize the attention class with a layer index."
            )

        kv_seq_len = q_len
        if past_key_value is not None:
            kv_seq_len += past_key_value.get_seq_length(self.layer_idx)

        # After eviction, the physical cache can be shorter than the true sequence length.
        # position_ids still carry true absolute positions, so rotary tables must be extended
        # to the real maximum position; otherwise cos[position_ids] can go out of bounds.
        rotary_seq_len = kv_seq_len
        if self.latent_eviction and position_ids is not None:
            rotary_seq_len = max(rotary_seq_len, int(position_ids.max()) + 1)

        cos, sin = self.rotary_emb(k_pe, seq_len=rotary_seq_len)
        q_pe, k_pe = apply_rotary_pos_emb(q_pe, k_pe, cos, sin, position_ids)
        # k_pe : [B, 1, q_len, qk_rope_head_dim]  (RoPE applied)

        # Weight absorption: split kv_b_proj in advance (q_abs is used for eviction scoring).
        # This must be computed before cache update, or _compute_keep_indices cannot use q_abs.
        # view is zero-copy, adds no parameters, and does not affect gradients.
        W_kv = self.kv_b_proj.weight.view(
            self.num_heads,
            self.qk_nope_head_dim + self.v_head_dim,
            self.kv_lora_rank,
        )
        W_UK = W_kv[:, : self.qk_nope_head_dim, :]  # [H, qk_nope_head_dim, kv_lora_rank]
        W_UV = W_kv[:, self.qk_nope_head_dim :, :]  # [H, v_head_dim,       kv_lora_rank]

        # q_abs = q_nope @ W_UK  → [B, H, q_len, kv_lora_rank]
        # Derivation: q_nope^T k_nope = q_nope^T W_UK c = (W_UK^T q_nope)^T c
        q_abs = torch.einsum("bhqd,hdr->bhqr", q_nope, W_UK)

        # Update cache: store latent (key_cache) and k_pe (value_cache).
        # key_cache   <- c_kv_normed  [B, 1, S, kv_lora_rank=512]
        # value_cache <- k_pe         [B, 1, S, qk_rope_head_dim=64]
        # Total is 576 dims/token, about 7x smaller than expanded K/V (4096 dims).
        c_kv_normed_4d = c_kv_normed.unsqueeze(1)  # [B, 1, q_len, kv_lora_rank]

        if past_key_value is not None:
            cache_kwargs = {"sin": sin, "cos": cos}

            _past_len_before = past_key_value.get_seq_length(self.layer_idx)
            _is_any_first_prefill = q_len > 1 and _past_len_before == 0

            # Must check before update: after update this layer cache is always non-empty.
            _is_first_prefill = (
                q_len > 1
                and self.latent_eviction
                and _past_len_before == 0
                and not getattr(self, '_decode_eviction_config', None)
            )

            # update() concatenates past + current and returns full-sequence latent and k_pe.
            # cached_latent : [B, 1, kv_seq_len, kv_lora_rank]
            # cached_kpe    : [B, 1, kv_seq_len, qk_rope_head_dim]
            cached_latent, cached_kpe = past_key_value.update(
                c_kv_normed_4d, k_pe, self.layer_idx, cache_kwargs
            )

            decode_config = getattr(self, '_decode_eviction_config', None)
            if decode_config is not None:
                decode_state = past_key_value._decode_eviction_state
                if (decode_state['initial'] and self.layer_idx in decode_config['score_layers']
                        and q_len > decode_config['max_cache_entries'] - decode_config['eviction_chunk']):
                    mid_score = self._compute_importance_scores(
                        c_kv_normed, q_abs=q_abs, W_UV=W_UV,
                        q_pe=q_pe, cached_kpe=cached_kpe)
                    if mid_score is not None:
                        full_score = mid_score.new_zeros((1, q_len))
                        ns = min(decode_config['sink_tokens'], q_len)
                        nr = min(decode_config['recent_tokens'], q_len - ns)
                        full_score[:, ns:q_len - nr if nr else q_len] = mid_score
                        decode_state['prefill_scores'][self.layer_idx] = full_score.detach()

            if _is_any_first_prefill:
                self._record_eviction_stats(
                    method=getattr(self, "_latent_experiment_method", "full_cache"),
                    initial_cache_length=cached_latent.shape[2],
                    kept_original_tokens=cached_latent.shape[2],
                    super_tokens=0,
                    final_cache_length=cached_latent.shape[2],
                    target_cache_entries=(
                        int(self.latent_eviction_target_cache_size)
                        if self.latent_eviction_target_cache_size is not None else None
                    ),
                )

                # Cross-layer persistence uses the same full cache in every layer
                # and enables only this observer, not eviction.
                observer = getattr(self, "_latent_importance_observer", None)
                if (observer is not None
                        and self.layer_idx in observer["layers"]
                        and not self.latent_eviction):
                    self._compute_importance_scores(
                        c_kv_normed, q_abs=q_abs, W_UV=W_UV,
                        q_pe=q_pe, cached_kpe=cached_kpe)

            if _is_first_prefill:
                # Multi-layer committee + soft-eviction super tokens.
                #
                # Committee scoring:
                #   each layer in score_layers computes importance scores independently;
                #   decision_layer (the last layer) averages scores across layers for a
                #   more stable aggregate before final eviction via _compute_keep_indices.
                #
                # Soft eviction via super tokens:
                #   evicted mid tokens are pooled by pool_ratio into weighted super tokens
                #   appended to cache for subsequent decode attention.
                D            = self.latent_eviction_decision_layer
                score_layers = set(getattr(self, 'latent_eviction_score_layers', [D]))

                # Committee layers: compute and accumulate per-layer importance scores.
                _eviction_mode = getattr(self, 'latent_eviction_mode', 'committee')
                if _eviction_mode == 'committee' and self.layer_idx in score_layers:
                    _info_this = self._compute_importance_scores(
                        c_kv_normed, q_abs=q_abs, W_UV=W_UV,
                        q_pe=q_pe, cached_kpe=cached_kpe)
                    if _info_this is not None:
                        if not hasattr(past_key_value, '_evict_scores_list'):
                            past_key_value._evict_scores_list = []
                        past_key_value._evict_scores_list.append(_info_this.detach())

                keep_indices = None

                # Decision layer: aggregate committee scores, then evict and append super tokens.
                if _eviction_mode == 'committee' and self.layer_idx == D:
                    _scores_list = getattr(past_key_value, '_evict_scores_list', None)
                    if _scores_list:
                        _agg_info = _aggregate_committee_scores(
                            [score.to(q_abs.device) for score in _scores_list],
                            getattr(
                                self,
                                "latent_eviction_committee_aggregation",
                                "raw_mean",
                            ),
                        )
                    else:
                        _agg_info = self._compute_importance_scores(
                            c_kv_normed, q_abs=q_abs, W_UV=W_UV,
                            q_pe=q_pe, cached_kpe=cached_kpe)

                    if _agg_info is not None:
                        _n_sink_d   = min(self.latent_eviction_sink_tokens,   q_len)
                        _n_recent_d = min(self.latent_eviction_recent_tokens,
                                          max(0, q_len - _n_sink_d))

                        if getattr(
                            self,
                            "latent_eviction_effective_support_router",
                            False,
                        ):
                            _tail_full = self._compute_observation_window_importance(
                                q_abs,
                                q_pe,
                                cached_latent,
                                cached_kpe,
                                window_queries=int(self.latent_eviction_tail_window),
                            )
                            keep_indices, _agg_info, _router = (
                                self._effective_support_keep_indices(
                                    c_kv_normed, _agg_info, _tail_full
                                )
                            )
                            _state = getattr(self, "_latent_experiment_state", None)
                            if _state is not None:
                                _state["router"] = dict(_router)
                        else:
                            _agg_info = self._fuse_committee_with_tail_scores(
                                _agg_info,
                                q_abs,
                                q_pe,
                                cached_latent,
                                cached_kpe,
                                _n_sink_d,
                                _n_recent_d,
                            )
                            keep_indices = self._compute_keep_indices(
                                c_kv_normed, _agg_info
                            )
                        past_key_value.shared_keep_indices = keep_indices
                        past_key_value._shared_agg_info    = (_agg_info, _n_sink_d, _n_recent_d)

                        # Retroactively trim layers 0..D-1 and append super tokens.
                        _ret_idx = keep_indices.unsqueeze(1).unsqueeze(-1)  # [B,1,keep_k,1]
                        _pool_r  = getattr(self, 'latent_eviction_pool_ratio', 0)
                        _pool_t  = getattr(self, 'latent_eviction_pool_temperature', 0.1)

                        for _prev in range(D):
                            if _cache_layer_count(past_key_value) > _prev:
                                _pl, _pk = _cache_get_layer(
                                    past_key_value, _prev
                                )
                                _local_idx = _ret_idx.to(_pl.device)
                                _tl = _pl.gather(2, _local_idx.expand(-1, 1, -1, _pl.shape[-1]))
                                _tk = _pk.gather(2, _local_idx.expand(-1, 1, -1, _pk.shape[-1]))
                                if _pool_r > 0:
                                    _sc, _sk = self._make_super_tokens(
                                        _pl, _pk, keep_indices, _agg_info,
                                        _n_sink_d, _n_recent_d, _pool_r, _pool_t)
                                    if _sc is not None:
                                        _tl = torch.cat([_tl, _sc],  dim=2)
                                        _tk = torch.cat([_tk, _sk],  dim=2)
                                _cache_set_layer(
                                    past_key_value, _prev, _tl, _tk
                                )
                                _state = getattr(self, "_latent_experiment_state", None)
                                if _state is not None:
                                    _state["per_layer"][_prev] = {
                                        "layer_idx": _prev,
                                        "method": getattr(self, "_latent_experiment_method", "committee"),
                                        "initial_cache_length": int(_pl.shape[2]),
                                        "kept_original_tokens": int(keep_indices.shape[1]),
                                        "super_tokens": int(_tl.shape[2] - keep_indices.shape[1]),
                                        "final_cache_length": int(_tl.shape[2]),
                                        "target_cache_entries": (
                                            int(self.latent_eviction_target_cache_size)
                                            if self.latent_eviction_target_cache_size is not None else None
                                        ),
                                        "tail_lambda": float(getattr(
                                            self, "latent_eviction_tail_lambda", 0.0
                                        )),
                                        "tail_window_queries": int(getattr(
                                            self, "latent_eviction_tail_window", 512
                                        )),
                                        "tail_fusion": (
                                            "effective_support_quota"
                                            if getattr(
                                                self,
                                                "latent_eviction_effective_support_router",
                                                False,
                                            )
                                            else "percentile_rank"
                                            if float(getattr(
                                                self,
                                                "latent_eviction_tail_lambda",
                                                0.0,
                                            )) > 0.0
                                            else "disabled"
                                        ),
                                    }

                        # Clear temporary accumulated scores.
                        if hasattr(past_key_value, '_evict_scores_list'):
                            del past_key_value._evict_scores_list

                elif _eviction_mode == 'committee' and self.layer_idx > D:
                    keep_indices = getattr(past_key_value, "shared_keep_indices", None)

                # ── StreamingLLM / H2O: per-layer independent eviction ────────
                if _eviction_mode == 'streaming':
                    _s_idx = self._streaming_keep_indices(
                        cached_latent.shape[2], cached_latent.device)
                    if _s_idx is not None:
                        _B   = cached_latent.shape[0]
                        _sei = _s_idx.view(1, 1, -1, 1)   # [1, 1, n_keep, 1]
                        _tl  = cached_latent.gather(
                            2, _sei.expand(_B, 1, -1, cached_latent.shape[-1]))
                        _tk  = cached_kpe.gather(
                            2, _sei.expand(_B, 1, -1, cached_kpe.shape[-1]))
                        _cache_set_layer(
                            past_key_value, self.layer_idx, _tl, _tk
                        )
                        self._record_eviction_stats(
                            method=getattr(self, "_latent_experiment_method", "streamingllm"),
                            initial_cache_length=cached_latent.shape[2],
                            kept_original_tokens=_tl.shape[2],
                            super_tokens=0,
                            final_cache_length=_tl.shape[2],
                            target_cache_entries=(
                                int(self.latent_eviction_target_cache_size)
                                if self.latent_eviction_target_cache_size is not None else None
                            ),
                        )
                        # Do NOT reassign cached_latent/cached_kpe here.
                        # Current-layer attention still computes over the full prefill
                        # sequence (consistent with the pre-built causal attention_mask).
                        # Eviction only takes effect for subsequent decode steps.
                        if self.layer_idx == self.config.num_hidden_layers - 1:
                            past_key_value._seen_tokens = _tl.shape[2]
                elif _eviction_mode in ('h2o', 'snapkv'):
                    if _eviction_mode == 'h2o':
                        _h_idx = self._h2o_keep_indices(
                            q_abs, q_pe, cached_latent, cached_kpe)
                    else:
                        _h_idx = self._observation_window_keep_indices(
                            q_abs, q_pe, cached_latent, cached_kpe)
                    if _h_idx is not None:
                        _B   = cached_latent.shape[0]
                        _hei = _h_idx.view(1, 1, -1, 1)   # [1, 1, n_keep, 1]
                        _tl  = cached_latent.gather(
                            2, _hei.expand(_B, 1, -1, cached_latent.shape[-1]))
                        _tk  = cached_kpe.gather(
                            2, _hei.expand(_B, 1, -1, cached_kpe.shape[-1]))
                        _cache_set_layer(
                            past_key_value, self.layer_idx, _tl, _tk
                        )
                        self._record_eviction_stats(
                            method=getattr(self, "_latent_experiment_method", "snapkv_mla_adapted"),
                            initial_cache_length=cached_latent.shape[2],
                            kept_original_tokens=_tl.shape[2],
                            super_tokens=0,
                            final_cache_length=_tl.shape[2],
                            target_cache_entries=(
                                int(self.latent_eviction_target_cache_size)
                                if self.latent_eviction_target_cache_size is not None else None
                            ),
                        )
                        # Same as streaming: do not touch cached_latent/cached_kpe
                        # so current-layer attention sees the full prefill sequence.
                        if self.layer_idx == self.config.num_hidden_layers - 1:
                            past_key_value._seen_tokens = _tl.shape[2]
                elif keep_indices is not None:
                    keep_indices = keep_indices.to(cached_latent.device)
                    # Synchronously trim both tracks (latent + k_pe) and append super tokens.
                    idx = keep_indices.unsqueeze(1).unsqueeze(-1)  # [B, 1, keep_k, 1]
                    trimmed_latent = cached_latent.gather(
                        2, idx.expand(-1, 1, -1, cached_latent.shape[-1])
                    )
                    trimmed_kpe = cached_kpe.gather(
                        2, idx.expand(-1, 1, -1, cached_kpe.shape[-1])
                    )

                    # Soft eviction: append super tokens to current-layer cache.
                    _pool_r = getattr(self, 'latent_eviction_pool_ratio', 0)
                    if _pool_r > 0:
                        _agg_t, _ns, _nr = getattr(
                            past_key_value, '_shared_agg_info',
                            (None, self.latent_eviction_sink_tokens,
                             self.latent_eviction_recent_tokens))
                        if _agg_t is not None:
                            _pool_t = getattr(self, 'latent_eviction_pool_temperature', 0.1)
                            _sc, _sk = self._make_super_tokens(
                                cached_latent, cached_kpe, keep_indices, _agg_t,
                                _ns, _nr, _pool_r, _pool_t)
                            if _sc is not None:
                                trimmed_latent = torch.cat([trimmed_latent, _sc],  dim=2)
                                trimmed_kpe    = torch.cat([trimmed_kpe,    _sk],  dim=2)

                    # Force overwrite current-layer cache.
                    _cache_set_layer(
                        past_key_value, self.layer_idx,
                        trimmed_latent, trimmed_kpe,
                    )
                    self._record_eviction_stats(
                        method=getattr(self, "_latent_experiment_method", "committee"),
                        initial_cache_length=cached_latent.shape[2],
                        kept_original_tokens=keep_indices.shape[1],
                        super_tokens=trimmed_latent.shape[2] - keep_indices.shape[1],
                        final_cache_length=trimmed_latent.shape[2],
                        target_cache_entries=(
                            int(self.latent_eviction_target_cache_size)
                            if self.latent_eviction_target_cache_size is not None else None
                        ),
                    )

                    # Update DynamicCache internal seen-token state.
                    if self.layer_idx == self.config.num_hidden_layers - 1:
                        past_key_value._seen_tokens = trimmed_latent.shape[2]
        else:
            # No cache: use only the current q_len tokens.
            cached_latent = c_kv_normed_4d  # [B, 1, q_len, kv_lora_rank]
            cached_kpe    = k_pe             # [B, 1, q_len, qk_rope_head_dim]

        # Attention scores.
        # W_UK / W_UV / q_abs were computed before cache update (see above).
        # cached_latent : [B, 1, kv_seq_len, kv_lora_rank]  <- broadcast to H heads
        # cached_kpe    : [B, 1, kv_seq_len, qk_rope_head_dim]
        kv_seq_len = cached_latent.shape[2]  # Use actual cached_latent length.
        assert attention_mask is not None
        if attention_mask is not None:
            if attention_mask.size() != (bsz, 1, q_len, kv_seq_len):
                raise ValueError(
                    f"Attention mask should be of size {(bsz, 1, q_len, kv_seq_len)}, "
                    f"but is {attention_mask.size()}"
                )
        # Compute exact attention in bounded query chunks. This preserves the
        # softmax domain (all K positions per query) while avoiding a full
        # [B, H, Q, K] allocation during long-context prefill.
        score_callback = None
        decode_config = getattr(self, '_decode_eviction_config', None)
        if (decode_config is not None and past_key_value is not None
                and not past_key_value._decode_eviction_state['initial']
                and self.layer_idx in decode_config['online_layers']):
            def score_callback(mass):
                state = past_key_value._decode_eviction_state
                decay = decode_config['decay']
                if decode_config['policy'] == 'h2o':
                    state['u'][self.layer_idx].add_(mass[0])
                else:
                    state['u'][self.layer_idx].mul_(decay).add_(mass[0], alpha=1.0 - decay)
                    state['z'][self.layer_idx].mul_(decay).add_(1.0 - decay)

        weighted_latent, attn_weights = _chunked_latent_attention(
            q_abs, q_pe, cached_latent, cached_kpe, attention_mask,
            softmax_scale=self.softmax_scale,
            chunk_size=256,
            dropout_p=self.attention_dropout,
            training=self.training,
            output_attentions=output_attentions,
            score_callback=score_callback,
        )
        # [B, H, q_len, kv_lora_rank]
        attn_output = torch.einsum("bhqr,hdr->bhqd", weighted_latent, W_UV)
        # [B, H, q_len, v_head_dim]

        if attn_output.size() != (bsz, self.num_heads, q_len, self.v_head_dim):
            raise ValueError(
                f"`attn_output` should be of size {(bsz, self.num_heads, q_len, self.v_head_dim)}, "
                f"but is {attn_output.size()}"
            )

        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(bsz, q_len, self.num_heads * self.v_head_dim)
        attn_output = self.o_proj(attn_output)

        if not output_attentions:
            attn_weights = None

        return attn_output, attn_weights, past_key_value





def compute_latent_info_score(
    compressed_kv: torch.Tensor,
    window: int = 4,
    w_norm: float = 0.4,
    w_entropy: float = 0.3,
    w_variance: float = 0.3,
    w_redundancy: float = 0.5,
) -> torch.Tensor:
    """
    Compute a composite *information score* for each latent KV vector (c_t^{KV}).

    Instead of a single metric, this blends several complementary signals so that
    a token is considered low-information if it is weak across the board OR is
    largely a duplicate of its neighbours. Tokens whose score falls below a
    threshold can then be evicted before the cache write ("read, forget the
    filler, remember the key parts").

    Signals (each min-max normalized to [0, 1] across the sequence):
        - L2 norm            : magnitude of the latent  (larger = richer)
        - negative entropy   : peakedness of softmax(c) (sharper = more specific)
        - per-dim variance   : spread across dimensions  (flatter = more redundant)
    Penalty:
        - neighbour redundancy: max cosine similarity to tokens within `window`
                                (high similarity = duplicate = less worth keeping)

    Composite:
        info = w_norm*norm + w_entropy*neg_entropy + w_variance*variance
               - w_redundancy*redundancy
    The positive weights are intended to sum to 1.0, so the informative part lies
    in [0, 1] and the redundancy penalty pulls duplicates down toward (and below) 0.

    Args:
        compressed_kv: [B, S, kv_lora_rank]  latent vectors after kv_a_proj_with_mqa
        window:        neighbour radius for redundancy detection
        w_norm/w_entropy/w_variance: weights of the informativeness signals
        w_redundancy:  weight of the neighbour-redundancy penalty

    Returns:
        info: [B, S]  composite information score, higher = more worth keeping
    """
    x = compressed_kv.float()
    bsz, seq_len, _ = x.shape

    # --- Signal 1: L2 norm (magnitude / richness) ---
    norm = x.norm(dim=-1)                                      # [B, S]

    # --- Signal 2: negative normalized entropy (distribution peakedness) ---
    prob = F.softmax(x, dim=-1)
    entropy = -(prob * (prob + 1e-10).log()).sum(dim=-1)      # [B, S]
    neg_entropy = -entropy                                     # peaked = more info

    # --- Signal 3: per-dimension variance (spread / non-flatness) ---
    variance = x.var(dim=-1)                                   # [B, S]

    # --- Penalty: neighbour redundancy via local cosine similarity ---
    # Compare each token only with up to `window` neighbours on each side using
    # cheap shifted dot-products (O(S * window * D)), avoiding a full S x S matrix.
    x_unit = F.normalize(x, dim=-1)                            # [B, S, D]
    redundancy = torch.zeros(bsz, seq_len, device=x.device, dtype=x.dtype)
    for offset in range(1, max(1, window) + 1):
        if offset >= seq_len:
            break
        # cosine similarity between token t and token (t - offset)
        sim = (x_unit[:, offset:, :] * x_unit[:, :-offset, :]).sum(dim=-1)  # [B, S-offset]
        # redundancy is symmetric: both tokens in the pair are "duplicates"
        redundancy[:, offset:] = torch.maximum(redundancy[:, offset:], sim)
        redundancy[:, :-offset] = torch.maximum(redundancy[:, :-offset], sim)

    # --- Composite information score ---
    info = (
        w_norm * _robust_normalize(norm)
        + w_entropy * _robust_normalize(neg_entropy)
        + w_variance * _robust_normalize(variance)
        - w_redundancy * _robust_normalize(redundancy)
    )
    return info

# Copied from transformers.models.llama.modeling_llama.LlamaFlashAttention2 with Llama->DeepseekV2
class DeepseekV2FlashAttention2(DeepseekV2Attention):
    """
    DeepseekV2 flash attention module. This module inherits from `DeepseekV2Attention` as the weights of the module stays
    untouched. The only required change would be on the forward pass where it needs to correctly call the public API of
    flash attention and deal with padding tokens in case the input contains any of them.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # TODO: Should be removed once Flash Attention for RoCm is bumped to 2.1.
        # flash_attn<2.1 generates top-left aligned causal mask, while what is needed here is bottom-right alignement, that was made default for flash_attn>=2.1. This attribute is used to handle this difference. Reference: https://github.com/Dao-AILab/flash-attention/releases/tag/v2.1.0.
        # Beware that with flash_attn<2.1, using q_seqlen != k_seqlen (except for the case q_seqlen == 1) produces a wrong mask (top-left).
        self._flash_attn_uses_top_left_mask = not is_flash_attn_greater_or_equal_2_10()

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.LongTensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Cache] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        **kwargs,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        # DeepseekV2FlashAttention2 attention does not support output_attentions
        if "padding_mask" in kwargs:
            warnings.warn(
                "Passing `padding_mask` is deprecated and will be removed in v4.37. Please make sure use `attention_mask` instead.`"
            )

            # overwrite attention_mask with padding_mask
            attention_mask = kwargs.pop("padding_mask")

        output_attentions = False

        bsz, q_len, _ = hidden_states.size()

        if self.q_lora_rank is None:
            q = self.q_proj(hidden_states)
        else:
            q = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(hidden_states)))
        q = q.view(bsz, q_len, self.num_heads, self.q_head_dim).transpose(1, 2)
        q_nope, q_pe = torch.split(
            q, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1
        )

        # Flash attention requires the input to have the shape
        # batch_size x seq_length x head_dim x hidden_dim
        # therefore we just need to keep the original shape
        compressed_kv = self.kv_a_proj_with_mqa(hidden_states)
        compressed_kv, k_pe = torch.split(
            compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1
        )
        k_pe = k_pe.view(bsz, q_len, 1, self.qk_rope_head_dim).transpose(1, 2)
        kv = (
            self.kv_b_proj(self.kv_a_layernorm(compressed_kv))
            .view(bsz, q_len, self.num_heads, self.qk_nope_head_dim + self.v_head_dim)
            .transpose(1, 2)
        )

        k_nope, value_states = torch.split(
            kv, [self.qk_nope_head_dim, self.v_head_dim], dim=-1
        )
        kv_seq_len = value_states.shape[-2]

        kv_seq_len = value_states.shape[-2]
        if past_key_value is not None:
            kv_seq_len += past_key_value.get_seq_length(self.layer_idx)

        # See eager forward: extend rotary tables to cover TRUE positions when
        # eviction shrinks the physical cache below the real sequence length.
        rotary_seq_len = kv_seq_len
        if self.latent_eviction and position_ids is not None:
            rotary_seq_len = max(rotary_seq_len, int(position_ids.max()) + 1)
        cos, sin = self.rotary_emb(value_states, seq_len=rotary_seq_len)
        q_pe, k_pe = apply_rotary_pos_emb(q_pe, k_pe, cos, sin, position_ids)

        query_states = k_pe.new_empty(bsz, self.num_heads, q_len, self.q_head_dim)
        query_states[:, :, :, : self.qk_nope_head_dim] = q_nope
        query_states[:, :, :, self.qk_nope_head_dim :] = q_pe

        key_states = k_pe.new_empty(bsz, self.num_heads, q_len, self.q_head_dim)
        key_states[:, :, :, : self.qk_nope_head_dim] = k_nope
        key_states[:, :, :, self.qk_nope_head_dim :] = k_pe

        if self.q_head_dim != self.v_head_dim:
            value_states = F.pad(value_states, [0, self.q_head_dim - self.v_head_dim])

        if past_key_value is not None:
            cache_kwargs = {"sin": sin, "cos": cos}  # Specific to RoPE models
            key_states, value_states = past_key_value.update(
                key_states, value_states, self.layer_idx, cache_kwargs
            )

        # TODO: These transpose are quite inefficient but Flash Attention requires the layout [batch_size, sequence_length, num_heads, head_dim]. We would need to refactor the KV cache
        # to be able to avoid many of these transpose/reshape/view.
        query_states = query_states.transpose(1, 2)
        key_states = key_states.transpose(1, 2)
        value_states = value_states.transpose(1, 2)

        dropout_rate = self.attention_dropout if self.training else 0.0

        # In PEFT, usually we cast the layer norms in float32 for training stability reasons
        # therefore the input hidden states gets silently casted in float32. Hence, we need
        # cast them back in the correct dtype just to be sure everything works as expected.
        # This might slowdown training & inference so it is recommended to not cast the LayerNorms
        # in fp32. (DeepseekV2RMSNorm handles it correctly)

        input_dtype = query_states.dtype
        if input_dtype == torch.float32:
            # Handle the case where the model is quantized
            if hasattr(self.config, "_pre_quantization_dtype"):
                target_dtype = self.config._pre_quantization_dtype
            elif torch.is_autocast_enabled():
                target_dtype = torch.get_autocast_gpu_dtype()
            else:
                target_dtype = (
                    self.q_proj.weight.dtype
                    if self.q_lora_rank is None
                    else self.q_a_proj.weight.dtype
                )

            logger.warning_once(
                f"The input hidden states seems to be silently casted in float32, this might be related to"
                f" the fact you have upcasted embedding or layer norm layers in float32. We will cast back the input in"
                f" {target_dtype}."
            )

            query_states = query_states.to(target_dtype)
            key_states = key_states.to(target_dtype)
            value_states = value_states.to(target_dtype)

        attn_output = self._flash_attention_forward(
            query_states,
            key_states,
            value_states,
            attention_mask,
            q_len,
            dropout=dropout_rate,
            softmax_scale=self.softmax_scale,
        )
        if self.q_head_dim != self.v_head_dim:
            attn_output = attn_output[:, :, :, : self.v_head_dim]

        attn_output = attn_output.reshape(
            bsz, q_len, self.num_heads * self.v_head_dim
        ).contiguous()
        attn_output = self.o_proj(attn_output)

        if not output_attentions:
            attn_weights = None

        return attn_output, attn_weights, past_key_value

    def _flash_attention_forward(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        query_length,
        dropout=0.0,
        softmax_scale=None,
    ):
        """
        Calls the forward method of Flash Attention - if the input hidden states contain at least one padding token
        first unpad the input, then computes the attention scores and pad the final attention scores.

        Args:
            query_states (`torch.Tensor`):
                Input query states to be passed to Flash Attention API
            key_states (`torch.Tensor`):
                Input key states to be passed to Flash Attention API
            value_states (`torch.Tensor`):
                Input value states to be passed to Flash Attention API
            attention_mask (`torch.Tensor`):
                The padding mask - corresponds to a tensor of size `(batch_size, seq_len)` where 0 stands for the
                position of padding tokens and 1 for the position of non-padding tokens.
            dropout (`int`, *optional*):
                Attention dropout
            softmax_scale (`float`, *optional*):
                The scaling of QK^T before applying softmax. Default to 1 / sqrt(head_dim)
        """
        if not self._flash_attn_uses_top_left_mask:
            causal = self.is_causal
        else:
            # TODO: Remove the `query_length != 1` check once Flash Attention for RoCm is bumped to 2.1. For details, please see the comment in DeepseekV2FlashAttention2 __init__.
            causal = self.is_causal and query_length != 1

        # Contains at least one padding token in the sequence
        if attention_mask is not None:
            batch_size = query_states.shape[0]
            (
                query_states,
                key_states,
                value_states,
                indices_q,
                cu_seq_lens,
                max_seq_lens,
            ) = self._upad_input(
                query_states, key_states, value_states, attention_mask, query_length
            )

            cu_seqlens_q, cu_seqlens_k = cu_seq_lens
            max_seqlen_in_batch_q, max_seqlen_in_batch_k = max_seq_lens

            attn_output_unpad = flash_attn_varlen_func(
                query_states,
                key_states,
                value_states,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_k=cu_seqlens_k,
                max_seqlen_q=max_seqlen_in_batch_q,
                max_seqlen_k=max_seqlen_in_batch_k,
                dropout_p=dropout,
                softmax_scale=softmax_scale,
                causal=causal,
            )

            attn_output = pad_input(
                attn_output_unpad, indices_q, batch_size, query_length
            )
        else:
            attn_output = flash_attn_func(
                query_states,
                key_states,
                value_states,
                dropout,
                softmax_scale=softmax_scale,
                causal=causal,
            )

        return attn_output

    def _upad_input(
        self, query_layer, key_layer, value_layer, attention_mask, query_length
    ):
        indices_k, cu_seqlens_k, max_seqlen_in_batch_k = _get_unpad_data(attention_mask)
        batch_size, kv_seq_len, num_key_value_heads, head_dim = key_layer.shape

        key_layer = index_first_axis(
            key_layer.reshape(batch_size * kv_seq_len, num_key_value_heads, head_dim),
            indices_k,
        )
        value_layer = index_first_axis(
            value_layer.reshape(batch_size * kv_seq_len, num_key_value_heads, head_dim),
            indices_k,
        )
        if query_length == kv_seq_len:
            query_layer = index_first_axis(
                query_layer.reshape(batch_size * kv_seq_len, self.num_heads, head_dim),
                indices_k,
            )
            cu_seqlens_q = cu_seqlens_k
            max_seqlen_in_batch_q = max_seqlen_in_batch_k
            indices_q = indices_k
        elif query_length == 1:
            max_seqlen_in_batch_q = 1
            cu_seqlens_q = torch.arange(
                batch_size + 1, dtype=torch.int32, device=query_layer.device
            )  # There is a memcpy here, that is very bad.
            indices_q = cu_seqlens_q[:-1]
            query_layer = query_layer.squeeze(1)
        else:
            # The -q_len: slice assumes left padding.
            attention_mask = attention_mask[:, -query_length:]
            query_layer, indices_q, cu_seqlens_q, max_seqlen_in_batch_q = unpad_input(
                query_layer, attention_mask
            )

        return (
            query_layer,
            key_layer,
            value_layer,
            indices_q,
            (cu_seqlens_q, cu_seqlens_k),
            (max_seqlen_in_batch_q, max_seqlen_in_batch_k),
        )


ATTENTION_CLASSES = {
    "eager": DeepseekV2Attention,
    "flash_attention_2": DeepseekV2FlashAttention2,
}


class DeepseekV2DecoderLayer(nn.Module):
    def __init__(self, config: DeepseekV2Config, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size

        self.self_attn = ATTENTION_CLASSES[config._attn_implementation](
            config=config, layer_idx=layer_idx
        )

        self.mlp = (
            DeepseekV2MoE(config)
            if (
                config.n_routed_experts is not None
                and layer_idx >= config.first_k_dense_replace
                and layer_idx % config.moe_layer_freq == 0
            )
            else DeepseekV2MLP(config)
        )
        self.input_layernorm = DeepseekV2RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.post_attention_layernorm = DeepseekV2RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor]] = None,
        output_attentions: Optional[bool] = False,
        use_cache: Optional[bool] = False,
        **kwargs,
    ) -> Tuple[
        torch.FloatTensor, Optional[Tuple[torch.FloatTensor, torch.FloatTensor]]
    ]:
        """
        Args:
            hidden_states (`torch.FloatTensor`): input to the layer of shape `(batch, seq_len, embed_dim)`
            attention_mask (`torch.FloatTensor`, *optional*):
                attention mask of size `(batch_size, sequence_length)` if flash attention is used or `(batch_size, 1,
                query_sequence_length, key_sequence_length)` if default attention is used.
            output_attentions (`bool`, *optional*):
                Whether or not to return the attentions tensors of all attention layers. See `attentions` under
                returned tensors for more detail.
            use_cache (`bool`, *optional*):
                If set to `True`, `past_key_values` key value states are returned and can be used to speed up decoding
                (see `past_key_values`).
            past_key_value (`Tuple(torch.FloatTensor)`, *optional*): cached past key and value projection states
        """
        if "padding_mask" in kwargs:
            warnings.warn(
                "Passing `padding_mask` is deprecated and will be removed in v4.37. Please make sure use `attention_mask` instead.`"
            )
        residual = hidden_states

        hidden_states = self.input_layernorm(hidden_states)

        # Self Attention
        hidden_states, self_attn_weights, present_key_value = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            output_attentions=output_attentions,
            use_cache=use_cache,
            **kwargs,
        )
        hidden_states = residual + hidden_states

        # Fully Connected
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        outputs = (hidden_states,)

        if output_attentions:
            outputs += (self_attn_weights,)

        if use_cache:
            outputs += (present_key_value,)

        return outputs


DeepseekV2_START_DOCSTRING = r"""
    This model inherits from [`PreTrainedModel`]. Check the superclass documentation for the generic methods the
    library implements for all its model (such as downloading or saving, resizing the input embeddings, pruning heads
    etc.)

    This model is also a PyTorch [torch.nn.Module](https://pytorch.org/docs/stable/nn.html#torch.nn.Module) subclass.
    Use it as a regular PyTorch Module and refer to the PyTorch documentation for all matter related to general usage
    and behavior.

    Parameters:
        config ([`DeepseekV2Config`]):
            Model configuration class with all the parameters of the model. Initializing with a config file does not
            load the weights associated with the model, only the configuration. Check out the
            [`~PreTrainedModel.from_pretrained`] method to load the model weights.
"""


@add_start_docstrings(
    "The bare DeepseekV2 Model outputting raw hidden-states without any specific head on top.",
    DeepseekV2_START_DOCSTRING,
)
class DeepseekV2PreTrainedModel(PreTrainedModel):
    config_class = DeepseekV2Config
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["DeepseekV2DecoderLayer"]
    _skip_keys_device_placement = ["past_key_values", "past_key_value"]
    _supports_flash_attn_2 = True
    _supports_cache_class = True

    def _init_weights(self, module):
        std = self.config.initializer_range
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()


DeepseekV2_INPUTS_DOCSTRING = r"""
    Args:
        input_ids (`torch.LongTensor` of shape `(batch_size, sequence_length)`):
            Indices of input sequence tokens in the vocabulary. Padding will be ignored by default should you provide
            it.

            Indices can be obtained using [`AutoTokenizer`]. See [`PreTrainedTokenizer.encode`] and
            [`PreTrainedTokenizer.__call__`] for details.

            [What are input IDs?](../glossary#input-ids)
        attention_mask (`torch.Tensor` of shape `(batch_size, sequence_length)`, *optional*):
            Mask to avoid performing attention on padding token indices. Mask values selected in `[0, 1]`:

            - 1 for tokens that are **not masked**,
            - 0 for tokens that are **masked**.

            [What are attention masks?](../glossary#attention-mask)

            Indices can be obtained using [`AutoTokenizer`]. See [`PreTrainedTokenizer.encode`] and
            [`PreTrainedTokenizer.__call__`] for details.

            If `past_key_values` is used, optionally only the last `input_ids` have to be input (see
            `past_key_values`).

            If you want to change padding behavior, you should read [`modeling_opt._prepare_decoder_attention_mask`]
            and modify to your needs. See diagram 1 in [the paper](https://arxiv.org/abs/1910.13461) for more
            information on the default strategy.

            - 1 indicates the head is **not masked**,
            - 0 indicates the head is **masked**.
        position_ids (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
            Indices of positions of each input sequence tokens in the position embeddings. Selected in the range `[0,
            config.n_positions - 1]`.

            [What are position IDs?](../glossary#position-ids)
        past_key_values (`Cache` or `tuple(tuple(torch.FloatTensor))`, *optional*):
            Pre-computed hidden-states (key and values in the self-attention blocks and in the cross-attention
            blocks) that can be used to speed up sequential decoding. This typically consists in the `past_key_values`
            returned by the model at a previous stage of decoding, when `use_cache=True` or `config.use_cache=True`.

            Two formats are allowed:
            - a [`~cache_utils.Cache`] instance;
            - Tuple of `tuple(torch.FloatTensor)` of length `config.n_layers`, with each tuple having 2 tensors of
            shape `(batch_size, num_heads, sequence_length, embed_size_per_head)`). This is also known as the legacy
            cache format.

            The model will output the same cache format that is fed as input. If no `past_key_values` are passed, the
            legacy cache format will be returned.

            If `past_key_values` are used, the user can optionally input only the last `input_ids` (those that don't
            have their past key value states given to this model) of shape `(batch_size, 1)` instead of all `input_ids`
            of shape `(batch_size, sequence_length)`.
        inputs_embeds (`torch.FloatTensor` of shape `(batch_size, sequence_length, hidden_size)`, *optional*):
            Optionally, instead of passing `input_ids` you can choose to directly pass an embedded representation. This
            is useful if you want more control over how to convert `input_ids` indices into associated vectors than the
            model's internal embedding lookup matrix.
        use_cache (`bool`, *optional*):
            If set to `True`, `past_key_values` key value states are returned and can be used to speed up decoding (see
            `past_key_values`).
        output_attentions (`bool`, *optional*):
            Whether or not to return the attentions tensors of all attention layers. See `attentions` under returned
            tensors for more detail.
        output_hidden_states (`bool`, *optional*):
            Whether or not to return the hidden states of all layers. See `hidden_states` under returned tensors for
            more detail.
        return_dict (`bool`, *optional*):
            Whether or not to return a [`~utils.ModelOutput`] instead of a plain tuple.
"""


@add_start_docstrings(
    "The bare DeepseekV2 Model outputting raw hidden-states without any specific head on top.",
    DeepseekV2_START_DOCSTRING,
)
class DeepseekV2Model(DeepseekV2PreTrainedModel):
    """
    Transformer decoder consisting of *config.num_hidden_layers* layers. Each layer is a [`DeepseekV2DecoderLayer`]

    Args:
        config: DeepseekV2Config
    """

    def __init__(self, config: DeepseekV2Config):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embed_tokens = nn.Embedding(
            config.vocab_size, config.hidden_size, self.padding_idx
        )
        self.layers = nn.ModuleList(
            [
                DeepseekV2DecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        self._use_flash_attention_2 = config._attn_implementation == "flash_attention_2"
        self.norm = DeepseekV2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        self.gradient_checkpointing = False
        # Initialize weights and apply final processing
        self.post_init()

    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, value):
        self.embed_tokens = value

    @add_start_docstrings_to_model_forward(DeepseekV2_INPUTS_DOCSTRING)
    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ) -> Union[Tuple, BaseModelOutputWithPast]:
        output_attentions = (
            output_attentions
            if output_attentions is not None
            else self.config.output_attentions
        )
        output_hidden_states = (
            output_hidden_states
            if output_hidden_states is not None
            else self.config.output_hidden_states
        )
        use_cache = use_cache if use_cache is not None else self.config.use_cache

        return_dict = (
            return_dict if return_dict is not None else self.config.use_return_dict
        )

        # retrieve input_ids and inputs_embeds
        if input_ids is not None and inputs_embeds is not None:
            raise ValueError(
                "You cannot specify both input_ids and inputs_embeds at the same time"
            )
        elif input_ids is not None:
            batch_size, seq_length = input_ids.shape[:2]
        elif inputs_embeds is not None:
            batch_size, seq_length = inputs_embeds.shape[:2]
        else:
            raise ValueError("You have to specify either input_ids or inputs_embeds")

        if self.gradient_checkpointing and self.training:
            if use_cache:
                logger.warning_once(
                    "`use_cache=True` is incompatible with gradient checkpointing. Setting `use_cache=False`transformers."
                )
                use_cache = False

        past_key_values_length = 0
        if use_cache:
            if past_key_values is None:
                # Modern Transformers expects a real empty Cache object.  Passing
                # None to from_legacy_cache() emits a warning and is no longer a
                # supported way to initialise manual decoding.
                past_key_values = DynamicCache()
                use_legacy_cache = False
            else:
                use_legacy_cache = not isinstance(past_key_values, Cache)
            if use_legacy_cache:
                past_key_values = DynamicCache.from_legacy_cache(past_key_values)
                if self.layers and self.layers[0].self_attn.latent_eviction:
                    use_legacy_cache = False
            past_key_values_length = past_key_values.get_seq_length()

        decode_config = getattr(self, '_decode_eviction_config', None)
        decode_initial = False
        if decode_config is not None:
            if self.training or not use_cache:
                raise ValueError('decode eviction requires eval mode and use_cache=True')
            if batch_size != 1:
                raise ValueError('decode eviction supports batch=1 only')
            if self._use_flash_attention_2:
                raise ValueError('decode eviction requires eager MLA attention')
            if attention_mask is not None and not bool(torch.all(attention_mask == 1)):
                raise ValueError('decode eviction does not support padding or custom masks')
            decode_initial = past_key_values_length == 0
            device = input_ids.device if input_ids is not None else inputs_embeds.device
            state = getattr(past_key_values, '_decode_eviction_state', None)
            if not decode_initial:
                if seq_length != 1:
                    raise ValueError('decode eviction supports single token decode only')
                if state is None:
                    raise ValueError('cache was not initialized with decode eviction')
            next_position = 0 if decode_initial else state['true_length']
            expected_positions = torch.arange(next_position, next_position + seq_length, device=device).unsqueeze(0)
            if position_ids is not None and not torch.equal(position_ids, expected_positions):
                raise ValueError('decode eviction requires true absolute position_ids')
            if decode_initial:
                state = dict(positions=torch.arange(seq_length, device=device), true_length=seq_length,
                             policy=decode_config['policy'],
                             u={}, z={}, initial=True, prefill_scores={}, decode_steps=0,
                             evictions=0, last_evicted=0, prefill_evicted=0,
                             generator=torch.Generator(device='cpu').manual_seed(decode_config['seed']))
                for layer in decode_config['online_layers']:
                    state['u'][layer] = torch.zeros(seq_length, device=device, dtype=torch.float32)
                    state['z'][layer] = torch.zeros(seq_length, device=device, dtype=torch.float32)
                past_key_values._decode_eviction_state = state
                next_position = 0
            else:
                next_position = state['true_length']
                state['positions'] = torch.cat([state['positions'], state['positions'].new_tensor([next_position])])
                for layer in state['u']:
                    state['u'][layer] = F.pad(state['u'][layer], (0, 1))
                    state['z'][layer] = F.pad(state['z'][layer], (0, 1))
                state['true_length'] += 1
                state['decode_steps'] += 1
                state['initial'] = False
            position_ids = expected_positions
            # The generation mask can describe full history; attention consumes only resident keys.
            attention_mask = torch.ones((1, past_key_values_length + seq_length), device=device, dtype=torch.long)

        if position_ids is None:
            device = input_ids.device if input_ids is not None else inputs_embeds.device
            position_ids = torch.arange(
                past_key_values_length,
                seq_length + past_key_values_length,
                dtype=torch.long,
                device=device,
            )
            position_ids = position_ids.unsqueeze(0)

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if self._use_flash_attention_2:
            # 2d mask is passed through the layers
            attention_mask = (
                attention_mask
                if (attention_mask is not None and 0 in attention_mask)
                else None
            )
        else:
            # 4d mask is passed through the layers
            attention_mask = _prepare_4d_causal_attention_mask(
                attention_mask,
                (batch_size, seq_length),
                inputs_embeds,
                past_key_values_length,
            )

        # embed positions
        hidden_states = inputs_embeds

        # decoder layers
        all_hidden_states = () if output_hidden_states else None
        all_self_attns = () if output_attentions else None
        next_decoder_cache = None

        for decoder_layer in self.layers:
            if output_hidden_states:
                all_hidden_states += (hidden_states,)

            if self.gradient_checkpointing and self.training:
                layer_outputs = self._gradient_checkpointing_func(
                    decoder_layer.__call__,
                    hidden_states,
                    attention_mask,
                    position_ids,
                    past_key_values,
                    output_attentions,
                    use_cache,
                )
            else:
                layer_outputs = decoder_layer(
                    hidden_states,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_value=past_key_values,
                    output_attentions=output_attentions,
                    use_cache=use_cache,
                )

            hidden_states = layer_outputs[0]

            if use_cache:
                next_decoder_cache = layer_outputs[2 if output_attentions else 1]

            if output_attentions:
                all_self_attns += (layer_outputs[1],)

        if decode_config is not None:
            _decode_commit(past_key_values, decode_config, decode_initial)

        hidden_states = self.norm(hidden_states)

        # add hidden states from the last decoder layer
        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        next_cache = None
        if use_cache:
            next_cache = (
                next_decoder_cache.to_legacy_cache()
                if use_legacy_cache
                else next_decoder_cache
            )
        if not return_dict:
            return tuple(
                v
                for v in [hidden_states, next_cache, all_hidden_states, all_self_attns]
                if v is not None
            )
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=next_cache,
            hidden_states=all_hidden_states,
            attentions=all_self_attns,
        )


class DeepseekV2ForCausalLM(DeepseekV2PreTrainedModel, GenerationMixin):
    _tied_weights_keys = ["lm_head.weight"]

    def __init__(self, config):
        super().__init__(config)
        self.model = DeepseekV2Model(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # Initialize weights and apply final processing
        self.post_init()

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def set_input_embeddings(self, value):
        self.model.embed_tokens = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def set_decoder(self, decoder):
        self.model = decoder

    def get_decoder(self):
        return self.model

    def configure_decode_eviction(
        self, enabled=True, policy='committee_ema', max_cache_entries=4096,
        eviction_chunk=128, sink_tokens=4, recent_tokens=128,
        decay=0.99, score_layers=None, seed=0, online_score_layers=None,
    ):
        """Configure cache-local, post-step hard eviction. Reconfigure only between requests.

        All policies share rank-coverage CarveKV prefill initialization. ``h2o``
        is a single-layer cumulative-attention MLA adaptation, not official H2O.
        No pooling, quantization, padding, beam search or speculative decoding.
        """
        if enabled:
            policies = {'committee_ema', 'single_ema', 'h2o', 'streaming', 'random', 'prefill_only'}
            layers = list([4, 6, 8, 12, 16] if score_layers is None else score_layers)
            if policy not in policies:
                raise ValueError('unknown decode eviction policy')
            if (not layers or len(set(layers)) != len(layers)
                    or any(i < 0 or i >= len(self.model.layers) for i in layers)):
                raise ValueError('score_layers must be unique valid layer indices')
            online_candidates = layers if online_score_layers is None else list(online_score_layers)
            if (not online_candidates or len(set(online_candidates)) != len(online_candidates)
                    or any(i < 0 or i >= len(self.model.layers) for i in online_candidates)):
                raise ValueError('online_score_layers must be unique valid layer indices')
            if not 0 <= decay < 1:
                raise ValueError('decay must be in [0, 1)')
            if (eviction_chunk < 1 or sink_tokens < 0 or recent_tokens < 1
                    or max_cache_entries - eviction_chunk <= sink_tokens + recent_tokens):
                raise ValueError('cache low watermark must exceed protected token count')
            if self.config._attn_implementation != 'eager':
                raise ValueError('decode eviction requires eager MLA attention')
            online = (online_candidates if policy == 'committee_ema' else
                      [max(online_candidates)] if policy in {'single_ema', 'h2o'} else [])
            config = dict(policy=policy, max_cache_entries=int(max_cache_entries),
                          eviction_chunk=int(eviction_chunk), sink_tokens=int(sink_tokens),
                          recent_tokens=int(recent_tokens), decay=float(decay),
                          score_layers=sorted(layers), online_layers=online, seed=int(seed))
        else:
            config = None
        self.model._decode_eviction_config = config
        self._latent_eviction_active = bool(enabled)
        for layer in self.model.layers:
            attn = layer.self_attn
            attn._decode_eviction_config = config
            attn.latent_eviction = bool(enabled)
            if enabled:
                if not hasattr(attn, '_decode_saved_prefill_options'):
                    names = ('latent_eviction_sink_tokens', 'latent_eviction_recent_tokens',
                             'latent_eviction_pool_ratio', 'latent_eviction_rope_complete_score',
                             'latent_eviction_query_sampling')
                    attn._decode_saved_prefill_options = {name: getattr(attn, name) for name in names}
                attn.latent_eviction_sink_tokens = int(sink_tokens)
                attn.latent_eviction_recent_tokens = int(recent_tokens)
                attn.latent_eviction_pool_ratio = 0
                attn.latent_eviction_rope_complete_score = True
                attn.latent_eviction_query_sampling = 'stratified'
            elif hasattr(attn, '_decode_saved_prefill_options'):
                for name, value in attn._decode_saved_prefill_options.items():
                    setattr(attn, name, value)
                del attn._decode_saved_prefill_options

    def get_decode_eviction_stats(self, cache):
        """Small per-step snapshot; tensor metadata is counted separately from cache data."""
        state = getattr(cache, '_decode_eviction_state', None)
        if state is None:
            return {}
        tensors = [state['positions'], *state['u'].values(), *state['z'].values()]
        return dict(policy=state['policy'],
                    true_length=state['true_length'], decode_steps=state['decode_steps'],
                    cache_entries=state['positions'].numel(), evictions=state['evictions'],
                    last_evicted=state['last_evicted'], prefill_evicted=state['prefill_evicted'],
                    metadata_bytes=sum(t.numel() * t.element_size() for t in tensors))

    def configure_latent_eviction(
        self,
        enabled: bool = True,
        threshold: float = 0.3,
        window: int = 4,
        prefill_only: bool = True,
    ):
        """
        Enable or disable latent KV-cache eviction during chunked prefill.

        Eviction is threshold-based: each token's latent is scored by
        compute_latent_info_score (L2 norm + negative entropy + per-dim variance,
        minus neighbour redundancy). Tokens scoring BELOW `threshold` are dropped
        before the cache write. The number of evicted tokens adapts to the content
        of each chunk — it is NOT a fixed percentage.

        Args:
            enabled:   True to activate eviction, False to disable.
            threshold: Info-score cutoff in roughly [-0.5, 1.0]. Higher = more
                       aggressive eviction (keeps fewer tokens). Typical: 0.2 ~ 0.4.
            window:    Neighbour radius used for redundancy (duplicate) detection.
            prefill_only: If True (default, recommended for the validation phase),
                       eviction runs ONLY during the one-shot prefill; the decode
                       loop stays strictly append-only (no per-token scoring/slicing,
                       so tokens/s is not hurt). Measure quality first, optimise the
                       online sliding-window eviction later.

        Example::

            model.configure_latent_eviction(enabled=True, threshold=0.3)
            # ... run generation as usual ...
            model.configure_latent_eviction(enabled=False)   # restore default
        """
        # Model-level flag + true-length counter used by prepare_inputs_for_generation
        # to keep position_ids (true) and attention_mask length (physical) consistent.
        if getattr(self.model, '_decode_eviction_config', None) is not None:
            self.configure_decode_eviction(enabled=False)
        self._latent_eviction_active = bool(enabled)
        self._latent_true_seqlen = 0
        for layer in self.model.layers:
            attn = layer.self_attn
            attn.latent_eviction = enabled
            attn.latent_eviction_threshold = float(threshold)
            attn.latent_eviction_window = int(window)
            attn.latent_eviction_prefill_only = bool(prefill_only)

    def configure_eviction_experiment(
        self,
        method: str,
        enabled: bool = True,
        target_cache_size: Optional[int] = None,
        score_queries: int = 512,
        collect_budget_diagnostics: bool = False,
    ):
        """Configure a named decision-grade experiment condition.

        This interface is deliberately narrower than mutating attention-module
        attributes in a runner.  All additions are disabled unless this method
        is called, and ``target_cache_size`` always denotes the physical cache
        length after any super-token pooling.
        """
        methods = {
            "full_cache": dict(mode="committee", score_layers=[4, 6, 8, 12, 16],
                               decision_layer=16, pool_ratio=0, tail_lambda=0.0),
            "carvekv": dict(mode="committee", score_layers=[4, 6, 8, 12, 16],
                            decision_layer=16, pool_ratio=4, tail_lambda=0.0),
            "hard_eviction": dict(mode="committee", score_layers=[4, 6, 8, 12, 16],
                                  decision_layer=16, pool_ratio=0, tail_lambda=0.0),
            "single_l6": dict(mode="committee", score_layers=[6],
                              decision_layer=6, pool_ratio=4, tail_lambda=0.0),
            "single_l12": dict(mode="committee", score_layers=[12],
                               decision_layer=12, pool_ratio=4, tail_lambda=0.0),
            # The historical fixed-ratio baseline is single-layer L16 and
            # hard eviction.  The runner supplies the exact fixed physical size.
            "fixed_ratio": dict(mode="committee", score_layers=[16],
                                decision_layer=16, pool_ratio=0, tail_lambda=0.0),
            "snapkv_mla_adapted": dict(mode="snapkv", score_layers=[16],
                                       decision_layer=16, pool_ratio=0, tail_lambda=0.0),
            "h2o_mla_adapted": dict(mode="h2o", score_layers=[16],
                                     decision_layer=16, pool_ratio=0, tail_lambda=0.0),
            "streamingllm": dict(mode="streaming", score_layers=[16],
                                 decision_layer=16, pool_ratio=0, tail_lambda=0.0),
            "tail_hybrid_020": dict(
                mode="committee", score_layers=[4, 6, 8, 12, 16],
                decision_layer=16, pool_ratio=4, tail_lambda=0.20,
            ),
            "tail_hybrid_035": dict(
                mode="committee", score_layers=[4, 6, 8, 12, 16],
                decision_layer=16, pool_ratio=4, tail_lambda=0.35,
            ),
            "tail_hybrid_050": dict(
                mode="committee", score_layers=[4, 6, 8, 12, 16],
                decision_layer=16, pool_ratio=4, tail_lambda=0.50,
            ),
            "tail_hybrid_065": dict(
                mode="committee", score_layers=[4, 6, 8, 12, 16],
                decision_layer=16, pool_ratio=4, tail_lambda=0.65,
            ),
            "tail_hybrid_080": dict(
                mode="committee", score_layers=[4, 6, 8, 12, 16],
                decision_layer=16, pool_ratio=4, tail_lambda=0.80,
            ),
            "tail_hybrid_100": dict(
                mode="committee", score_layers=[4, 6, 8, 12, 16],
                decision_layer=16, pool_ratio=4, tail_lambda=1.00,
            ),
            "rope_rank_mean": dict(
                mode="committee", score_layers=[4, 6, 8, 12, 16],
                decision_layer=16, pool_ratio=4, tail_lambda=0.0,
                rope_complete=True, query_sampling="stratified",
                committee_aggregation="rank_mean",
            ),
            "rope_rank_coverage": dict(
                mode="committee", score_layers=[4, 6, 8, 12, 16],
                decision_layer=16, pool_ratio=4, tail_lambda=0.0,
                rope_complete=True, query_sampling="stratified",
                committee_aggregation="rank_coverage",
            ),
            "effective_support_routed": dict(
                mode="committee", score_layers=[4, 6, 8, 12, 16],
                decision_layer=16, pool_ratio=4, tail_lambda=0.0,
                rope_complete=True, query_sampling="stratified",
                committee_aggregation="rank_coverage",
                effective_support_router=True,
            ),
        }
        routed_ablations = {
            "routed_global_only": dict(fixed_tail_fraction=0.0),
            "routed_tail_only": dict(fixed_tail_fraction=1.0),
            "routed_fixed_quota": dict(fixed_tail_fraction=0.5),
            "routed_rank_mean": dict(committee_aggregation="rank_mean"),
            "routed_single_l16": dict(score_layers=[16]),
            "routed_no_pooling": dict(pool_ratio=0),
        }
        for name, overrides in routed_ablations.items():
            methods[name] = {**methods["effective_support_routed"], **overrides}
        methods["snapkv_mla_smoothed"] = {
            **methods["snapkv_mla_adapted"], "score_smoothing_kernel": 5,
        }
        if method not in methods:
            raise ValueError(f"Unknown eviction experiment method: {method}")
        if target_cache_size is not None and int(target_cache_size) < 1:
            raise ValueError("target_cache_size must be positive")

        spec = methods[method]
        if getattr(self.model, '_decode_eviction_config', None) is not None:
            self.configure_decode_eviction(enabled=False)
        self._latent_eviction_active = bool(enabled)
        self._latent_true_seqlen = 0
        tail_lambda = float(spec["tail_lambda"])
        rope_complete = bool(spec.get("rope_complete", False))
        query_sampling = str(spec.get("query_sampling", "random"))
        committee_aggregation = str(
            spec.get("committee_aggregation", "raw_mean")
        )
        effective_support_router = bool(
            spec.get("effective_support_router", False)
        )
        tail_fusion = (
            "effective_support_quota"
            if effective_support_router
            else "percentile_rank" if tail_lambda > 0.0 else "disabled"
        )
        shared_state = {
            "per_layer": {},
            "method": method,
            "tail_lambda": tail_lambda,
            "tail_window_queries": int(score_queries),
            "tail_fusion": tail_fusion,
        }
        if effective_support_router:
            shared_state["effective_support_router"] = True
        if rope_complete:
            shared_state.update({
                "rope_complete_score": True,
                "query_sampling": query_sampling,
                "committee_aggregation": committee_aggregation,
            })
        for layer in self.model.layers:
            attn = layer.self_attn
            attn.latent_eviction = bool(enabled)
            attn.latent_eviction_mode = spec["mode"]
            attn.latent_eviction_score_layers = list(spec["score_layers"])
            attn.latent_eviction_decision_layer = int(spec["decision_layer"])
            attn.latent_eviction_pool_ratio = int(spec["pool_ratio"])
            attn.latent_eviction_target_cache_size = (
                int(target_cache_size) if target_cache_size is not None else None
            )
            attn.latent_eviction_score_queries = int(score_queries)
            attn.latent_eviction_tail_lambda = tail_lambda
            attn.latent_eviction_tail_window = int(score_queries)
            attn.latent_eviction_rope_complete_score = rope_complete
            attn.latent_eviction_query_sampling = query_sampling
            attn.latent_eviction_committee_aggregation = committee_aggregation
            attn.latent_eviction_effective_support_router = effective_support_router
            attn.latent_eviction_fixed_tail_fraction = spec.get("fixed_tail_fraction")
            attn.latent_eviction_score_smoothing_kernel = int(spec.get("score_smoothing_kernel", 1))
            attn.latent_eviction_collect_budget_diagnostics = bool(
                collect_budget_diagnostics
            )
            attn._latent_experiment_method = method
            attn._latent_experiment_state = shared_state
            attn._latent_last_eviction_stats = None

    def configure_importance_observer(
        self,
        layers,
        callback,
        seed: int = 0,
        rope_complete: bool = False,
        query_sampling: str = "random",
    ):
        """Observe per-layer importance vectors using shared sampled query rows."""
        if query_sampling not in {"random", "stratified"}:
            raise ValueError("query_sampling must be 'random' or 'stratified'")
        layer_set = {int(layer) for layer in layers}
        state = {
            "layers": layer_set,
            "callback": callback,
            "seed": int(seed),
            "sample_positions": {},
        }
        for layer in self.model.layers:
            attn = layer.self_attn
            attn._latent_importance_observer = state
            attn.latent_eviction_rope_complete_score = bool(rope_complete)
            attn.latent_eviction_query_sampling = query_sampling

    def _notify_importance_observer(self, layer_idx, scores, sample_positions):
        """Small public test/debug hook using the configured observer callback."""
        attn = self.model.layers[int(layer_idx)].self_attn
        state = getattr(attn, "_latent_importance_observer", None)
        if state is None or int(layer_idx) not in state["layers"]:
            return
        callback = state.get("callback")
        if callback is not None:
            callback({
                "layer_idx": int(layer_idx),
                "scores": scores.detach().float().cpu(),
                "sample_positions": sample_positions.detach().cpu(),
            })

    def get_last_eviction_stats(self):
        """Return a defensive copy of the latest per-layer physical sizes."""
        layers = [layer.self_attn for layer in self.model.layers]
        shared = getattr(layers[0], "_latent_experiment_state", None) if layers else None
        if shared is not None and shared.get("per_layer"):
            records = [shared["per_layer"][idx]
                       for idx in sorted(shared["per_layer"])]
        else:
            records = [getattr(attn, "_latent_last_eviction_stats", None)
                       for attn in layers]
            records = [record for record in records if record is not None]
        result = {
            "per_layer": copy.deepcopy(records),
            "final_cache_lengths": [int(record["final_cache_length"])
                                    for record in records],
        }
        targets = [record.get("target_cache_entries") for record in records
                   if record.get("target_cache_entries") is not None]
        if targets:
            result["target_cache_entries"] = int(targets[0])
        if shared is not None and shared.get("router") is not None:
            result["router"] = copy.deepcopy(shared["router"])
        if shared is not None and shared.get("adaptive_budget") is not None:
            result["adaptive_budget"] = copy.deepcopy(shared["adaptive_budget"])
        return result

    def clear_eviction_experiment_state(self):
        """Drop observers and run metadata without touching model weights."""
        for layer in self.model.layers:
            attn = layer.self_attn
            attn._latent_importance_observer = None
            attn._latent_experiment_state = None
            attn._latent_last_eviction_stats = None
            attn.latent_eviction_target_cache_size = None

    @add_start_docstrings_to_model_forward(DeepseekV2_INPUTS_DOCSTRING)
    @replace_return_docstrings(
        output_type=CausalLMOutputWithPast, config_class=_CONFIG_FOR_DOC
    )
    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        r"""
        Args:
            labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
                Labels for computing the masked language modeling loss. Indices should either be in `[0, transformers.,
                config.vocab_size]` or -100 (see `input_ids` docstring). Tokens with indices set to `-100` are ignored
                (masked), the loss is only computed for the tokens with labels in `[0, transformers., config.vocab_size]`.

        Returns:

        Example:

        ```python
        >>> from transformers import AutoTokenizer, DeepseekV2ForCausalLM

        >>> model = DeepseekV2ForCausalLM.from_pretrained(PATH_TO_CONVERTED_WEIGHTS)
        >>> tokenizer = AutoTokenizer.from_pretrained(PATH_TO_CONVERTED_TOKENIZER)

        >>> prompt = "Hey, are you conscious? Can you talk to me?"
        >>> inputs = tokenizer(prompt, return_tensors="pt")

        >>> # Generate
        >>> generate_ids = model.generate(inputs.input_ids, max_length=30)
        >>> tokenizer.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        "Hey, are you conscious? Can you talk to me?\nI'm not conscious, but I can talk to you."
        ```"""
        output_attentions = (
            output_attentions
            if output_attentions is not None
            else self.config.output_attentions
        )
        output_hidden_states = (
            output_hidden_states
            if output_hidden_states is not None
            else self.config.output_hidden_states
        )
        return_dict = (
            return_dict if return_dict is not None else self.config.use_return_dict
        )

        # decoder outputs consists of (dec_features, layer_state, dec_hidden, dec_attn)
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

        hidden_states = outputs[0]
        logits = self.lm_head(hidden_states)
        logits = logits.float()

        loss = None
        if labels is not None:
            # Shift so that tokens < n predict n
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            # Flatten the tokens
            loss_fct = CrossEntropyLoss()
            shift_logits = shift_logits.view(-1, self.config.vocab_size)
            shift_labels = shift_labels.view(-1)
            # Enable model parallelism
            shift_labels = shift_labels.to(shift_logits.device)
            loss = loss_fct(shift_logits, shift_labels)

        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    def prepare_inputs_for_generation(
        self,
        input_ids,
        past_key_values=None,
        attention_mask=None,
        inputs_embeds=None,
        **kwargs,
    ):
        if getattr(self.model, '_decode_eviction_config', None) is not None:
            if kwargs.get('num_beams', 1) != 1:
                raise ValueError('decode eviction does not support beam search')
            state = getattr(past_key_values, '_decode_eviction_state', None)
            if state is None:
                new_ids = input_ids
                start = 0
                physical_length = 0
            else:
                # This path consumes full generated ids or one explicit new token.
                if input_ids.shape[1] not in (1, state['true_length'] + 1):
                    raise ValueError('decode eviction supports a single new token')
                new_ids = input_ids[:, -1:]
                start = state['true_length']
                physical_length = past_key_values.get_seq_length()
            if attention_mask is not None and not bool(torch.all(attention_mask == 1)):
                raise ValueError('decode eviction does not support padding')
            result = dict(input_ids=new_ids, past_key_values=past_key_values,
                          position_ids=torch.arange(start, start + new_ids.shape[1], device=input_ids.device).unsqueeze(0),
                          attention_mask=torch.ones((1, physical_length + new_ids.shape[1]),
                                                    dtype=torch.long, device=input_ids.device),
                          use_cache=True)
            if inputs_embeds is not None:
                raise ValueError('decode generation expects input_ids, not inputs_embeds')
            return result
        # ===== Latent-eviction-aware path =====
        # When eviction is on, the physical KV cache is SHORTER than the true
        # sequence length. HF's default machinery assumes cache_len == seq_len,
        # which would otherwise:
        #   (a) mis-trim input_ids via the (now smaller) seen_tokens,
        #   (b) build an attention_mask whose length (true) mismatches the physical
        #       KV length and crash the attention kernel, and
        #   (c) derive wrong position_ids.
        # We therefore fully synthesise the inputs here: feed only the genuinely
        # new token(s), supply TRUE absolute position_ids (for correct RoPE), and a
        # physical-length all-ones attention_mask (for shape-consistent kernels).
        if getattr(self, "_latent_eviction_active", False):
            bsz = input_ids.shape[0]
            is_prefill = past_key_values is None or (
                isinstance(past_key_values, Cache)
                and past_key_values.get_seq_length() == 0
            )
            if is_prefill:
                # Record true context length; let the prompt run through normally.
                self._latent_true_seqlen = input_ids.shape[1]
                position_ids = torch.arange(
                    input_ids.shape[1], dtype=torch.long, device=input_ids.device
                ).unsqueeze(0)
                if inputs_embeds is not None:
                    model_inputs = {"inputs_embeds": inputs_embeds}
                else:
                    model_inputs = {"input_ids": input_ids}
                model_inputs.update(
                    {
                        "position_ids": position_ids,
                        "past_key_values": past_key_values,
                        "use_cache": kwargs.get("use_cache"),
                        "attention_mask": attention_mask,
                    }
                )
                return model_inputs

            # ----- Decode step -----
            true_len = getattr(self, "_latent_true_seqlen", input_ids.shape[1] - 1)
            new = input_ids.shape[1] - true_len
            if new < 1:
                new = 1
            new_input_ids = input_ids[:, -new:]
            # TRUE absolute positions for the new token(s) -> correct RoPE phase.
            position_ids = (
                torch.arange(
                    true_len, true_len + new, dtype=torch.long, device=input_ids.device
                )
                .unsqueeze(0)
                .expand(bsz, -1)
            )
            # Physical-length all-ones mask -> matches the (compressed) KV cache, so
            # both the eager 4D-mask path and the flash unpad path stay shape-safe.
            physical_len = past_key_values.get_seq_length()
            phys_mask = torch.ones(
                bsz, physical_len + new, dtype=torch.long, device=input_ids.device
            )
            self._latent_true_seqlen = true_len + new
            return {
                "input_ids": new_input_ids,
                "position_ids": position_ids,
                "past_key_values": past_key_values,
                "use_cache": kwargs.get("use_cache"),
                "attention_mask": phys_mask,
            }
        # ===== Default path (unchanged) =====
        if past_key_values is not None:
            if isinstance(past_key_values, Cache):
                cache_length, past_length, max_cache_length = (
                    _cache_lengths_for_generation(past_key_values)
                )
            else:
                cache_length = past_length = past_key_values[0][0].shape[2]
                max_cache_length = None

            # Keep only the unprocessed tokens:
            # 1 - If the length of the attention_mask exceeds the length of input_ids, then we are in a setting where
            # some of the inputs are exclusivelly passed as part of the cache (e.g. when passing input_embeds as
            # input)
            if (
                attention_mask is not None
                and attention_mask.shape[1] > input_ids.shape[1]
            ):
                input_ids = input_ids[:, -(attention_mask.shape[1] - past_length) :]
            # 2 - If the past_length is smaller than input_ids', then input_ids holds all input tokens. We can discard
            # input_ids based on the past_length.
            elif past_length < input_ids.shape[1]:
                input_ids = input_ids[:, past_length:]
            # 3 - Otherwise (past_length >= input_ids.shape[1]), let's assume input_ids only has unprocessed tokens.

            # If we are about to go beyond the maximum cache length, we need to crop the input attention mask.
            if (
                max_cache_length is not None
                and attention_mask is not None
                and cache_length + input_ids.shape[1] > max_cache_length
            ):
                attention_mask = attention_mask[:, -max_cache_length:]

        position_ids = kwargs.get("position_ids", None)
        if attention_mask is not None and position_ids is None:
            # create position_ids on the fly for batch generation
            position_ids = attention_mask.long().cumsum(-1) - 1
            position_ids.masked_fill_(attention_mask == 0, 1)
        # Recent GenerationMixin versions also pass full-history position_ids.
        # Trim explicit positions together with input_ids on cached decode.
        if position_ids is not None and past_key_values is not None:
            position_ids = position_ids[:, -input_ids.shape[1] :]

        # if `inputs_embeds` are passed, we only want to use them in the 1st generation step
        if inputs_embeds is not None and past_key_values is None:
            model_inputs = {"inputs_embeds": inputs_embeds}
        else:
            model_inputs = {"input_ids": input_ids}

        model_inputs.update(
            {
                "position_ids": position_ids,
                "past_key_values": past_key_values,
                "use_cache": kwargs.get("use_cache"),
                "attention_mask": attention_mask,
            }
        )
        return model_inputs

    @staticmethod
    def _reorder_cache(past_key_values, beam_idx):
        reordered_past = ()
        for layer_past in past_key_values:
            reordered_past += (
                tuple(
                    past_state.index_select(0, beam_idx.to(past_state.device))
                    for past_state in layer_past
                ),
            )
        return reordered_past


@add_start_docstrings(
    """
    The DeepseekV2 Model transformer with a sequence classification head on top (linear layer).

    [`DeepseekV2ForSequenceClassification`] uses the last token in order to do the classification, as other causal models
    (e.g. GPT-2) do.

    Since it does classification on the last token, it requires to know the position of the last token. If a
    `pad_token_id` is defined in the configuration, it finds the last token that is not a padding token in each row. If
    no `pad_token_id` is defined, it simply takes the last value in each row of the batch. Since it cannot guess the
    padding tokens when `inputs_embeds` are passed instead of `input_ids`, it does the same (take the last value in
    each row of the batch).
    """,
    DeepseekV2_START_DOCSTRING,
)
class DeepseekV2ForSequenceClassification(DeepseekV2PreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.model = DeepseekV2Model(config)
        self.score = nn.Linear(config.hidden_size, self.num_labels, bias=False)

        # Initialize weights and apply final processing
        self.post_init()

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def set_input_embeddings(self, value):
        self.model.embed_tokens = value

    @add_start_docstrings_to_model_forward(DeepseekV2_INPUTS_DOCSTRING)
    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ) -> Union[Tuple, SequenceClassifierOutputWithPast]:
        r"""
        labels (`torch.LongTensor` of shape `(batch_size,)`, *optional*):
            Labels for computing the sequence classification/regression loss. Indices should be in `[0, transformers.,
            config.num_labels - 1]`. If `config.num_labels == 1` a regression loss is computed (Mean-Square loss), If
            `config.num_labels > 1` a classification loss is computed (Cross-Entropy).
        """
        return_dict = (
            return_dict if return_dict is not None else self.config.use_return_dict
        )

        transformer_outputs = self.model(
            input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
        hidden_states = transformer_outputs[0]
        logits = self.score(hidden_states)

        if input_ids is not None:
            batch_size = input_ids.shape[0]
        else:
            batch_size = inputs_embeds.shape[0]

        if self.config.pad_token_id is None and batch_size != 1:
            raise ValueError(
                "Cannot handle batch sizes > 1 if no padding token is defined."
            )
        if self.config.pad_token_id is None:
            sequence_lengths = -1
        else:
            if input_ids is not None:
                sequence_lengths = (
                    torch.eq(input_ids, self.config.pad_token_id).int().argmax(-1) - 1
                ).to(logits.device)
            else:
                sequence_lengths = -1

        pooled_logits = logits[
            torch.arange(batch_size, device=logits.device), sequence_lengths
        ]

        loss = None
        if labels is not None:
            labels = labels.to(logits.device)
            if self.config.problem_type is None:
                if self.num_labels == 1:
                    self.config.problem_type = "regression"
                elif self.num_labels > 1 and (
                    labels.dtype == torch.long or labels.dtype == torch.int
                ):
                    self.config.problem_type = "single_label_classification"
                else:
                    self.config.problem_type = "multi_label_classification"

            if self.config.problem_type == "regression":
                loss_fct = MSELoss()
                if self.num_labels == 1:
                    loss = loss_fct(pooled_logits.squeeze(), labels.squeeze())
                else:
                    loss = loss_fct(pooled_logits, labels)
            elif self.config.problem_type == "single_label_classification":
                loss_fct = CrossEntropyLoss()
                loss = loss_fct(
                    pooled_logits.view(-1, self.num_labels), labels.view(-1)
                )
            elif self.config.problem_type == "multi_label_classification":
                loss_fct = BCEWithLogitsLoss()
                loss = loss_fct(pooled_logits, labels)
        if not return_dict:
            output = (pooled_logits,) + transformer_outputs[1:]
            return ((loss,) + output) if loss is not None else output

        return SequenceClassifierOutputWithPast(
            loss=loss,
            logits=pooled_logits,
            past_key_values=transformer_outputs.past_key_values,
            hidden_states=transformer_outputs.hidden_states,
            attentions=transformer_outputs.attentions,
        )
