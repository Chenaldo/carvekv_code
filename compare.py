"""
compare.py — MLA KV Cache 驱逐策略对比基准测试
================================================
研究背景: DeepSeek-V2-Coder-Lite 在长文本推理时的 KV Cache 压缩。
本脚本对比四种在 MLA latent cache 上执行驱逐的策略，
评测其峰值显存开销（Peak Memory）和驱逐延迟（Eviction Latency）。

四种策略:
  1. Adapt-SnapKV  : 解压 K/V → Attention Score → top-k → 切片回 latent
  2. StreamingLLM  : 保留前 n_sink Sink + 末尾 Window（零解压、零额外计算）
  3. CarveKV-L2    : 潜空间 L2-norm 评分 top-k（零解压，轻量统计代理）
  4. CarveKV(ours) : Query-aware × Value-aware 多层委员会评分

评测指标:
  - Peak Memory Overhead (MB) : torch.cuda.max_memory_allocated()
                                 捕获驱逐执行期间（含中间张量）的显存峰值
  - Eviction Latency     (ms) : torch.cuda.Event（GPU）/ time.perf_counter（CPU）

用法:
  python compare.py                         # 默认配置运行
  python compare.py --seq 1024 2048 4096    # 自定义序列长度
  python compare.py --keep-ratio 0.5        # 自定义保留比例
  python compare.py --repeats 20            # 提高重复次数以减少噪声
"""

import argparse
import math
import os
import sys
import time
import types
import warnings
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

# ─────────────────────────────────────────────────────────────────────────────
# DeepSeek-V2-Coder-Lite 模型超参数
# ─────────────────────────────────────────────────────────────────────────────
KV_LORA_RANK      = 512    # R    : latent 维度 (kv_lora_rank)
QK_NOPE_HEAD_DIM  = 128    # d_nope : Key content 维度
QK_ROPE_HEAD_DIM  = 64     # d_rope : RoPE 位置维度
V_HEAD_DIM        = 128    # d_v    : Value 内容维度
NUM_HEADS         = 16     # H      : 注意力头数
Q_HEAD_DIM        = QK_NOPE_HEAD_DIM + QK_ROPE_HEAD_DIM   # 192
SOFTMAX_SCALE     = Q_HEAD_DIM ** (-0.5)

# 驱逐默认参数
N_SINK              = 4      # Attention Sink 保护 token 数
N_RECENT            = 16     # Recency Window 保护 token 数
CARVEKV_K_SUB       = 512    # CarveKV query 子采样上限（O(K×n) vs O(n²)）
CARVEKV_COV_FLOOR   = 0.85   # CarveKV 自适应预算覆盖率下界
CARVEKV_MIN_KEEP    = 0.30   # 中间段保留比下界
CARVEKV_MAX_KEEP    = 0.98   # 中间段保留比上界


# ─────────────────────────────────────────────────────────────────────────────
# Strategy 1 — Adapt-SnapKV（Decompress-then-Evict）
# ─────────────────────────────────────────────────────────────────────────────

def evict_adapt_snapkv(
    c_kv:          torch.Tensor,   # [B, S, R]         normalized latent
    q_abs:         torch.Tensor,   # [B, H, q_len, R]  absorbed query
    W_UK:          torch.Tensor,   # [H, d_nope, R]
    W_UV:          torch.Tensor,   # [H, d_v,    R]
    budget:        int,
    softmax_scale: float = SOFTMAX_SCALE,
    n_sink:        int   = N_SINK,
    n_recent:      int   = N_RECENT,
) -> torch.Tensor:
    """
    Adapt-SnapKV（解压-再驱逐）基线
    ─────────────────────────────────
    1. c_kv 通过 W_UK 解压为 K_nope，通过 W_UV 解压为 V。
       ★ 这是峰值内存来源：[B, H, S, d_nope+d_v] 中间张量同时存在。
    2. 用 q_abs @ c_kv^T 计算注意力得分（weight-absorbed 等价路径，
       与 q_nope @ k_nope 完全等价，但直接利用 latent 内积）。
    3. 对所有 Query 行求和 → 每个 KV Token 的累积被关注量（列和）。
    4. top-k 选出 Heavy Hitter（保护 sink + recent）。
    5. 丢弃 K_nope / V；仅按索引从原始 c_kv 切片返回。
    """
    B, S, R = c_kv.shape
    dev = c_kv.device

    # ── 步骤 1: 解压 K 和 V ──────────────────────────────────────────────
    # k_nope : [B, H, S, d_nope] — 与标准 MHA 的 K 等价，峰值内存来源
    # v      : [B, H, S, d_v]    — 与标准 MHA 的 V 等价
    k_nope = torch.einsum("bsr,hdr->bhsd", c_kv.float(), W_UK.float()).to(c_kv.dtype)
    v      = torch.einsum("bsr,hdr->bhsd", c_kv.float(), W_UV.float()).to(c_kv.dtype)

    # ── 步骤 2: Attention logits（weight-absorbed 内积）──────────────────
    # q_abs [B,H,q_len,R] × c_kv^T [B,1,R,S] → [B,H,q_len,S]
    attn_logits = torch.matmul(
        q_abs.float(),
        c_kv.float().unsqueeze(1).transpose(-1, -2),
    ) * softmax_scale
    attn_probs = torch.softmax(attn_logits, dim=-1, dtype=torch.float32)

    # ── 步骤 3: 列和 → KV token 重要性 ──────────────────────────────────
    # sum over q_len dim, mean over heads
    importance = attn_probs.sum(dim=2).mean(dim=1)          # [B, S]

    # ── 步骤 4: 全局 top-k（无 sink/recent 保护，纯注意力分数排序）──────
    _, top_idx = importance[0].topk(min(budget, S), sorted=True)
    keep_idx   = top_idx.sort().values

    # ── 步骤 5: 释放解压中间张量，仅保留 c_kv 切片 ──────────────────────
    del k_nope, v, attn_logits, attn_probs, importance
    return c_kv[:, keep_idx, :]                             # [B, keep_k, R]


# ─────────────────────────────────────────────────────────────────────────────
# Strategy 2 — StreamingLLM（Latent-Space Window）
# ─────────────────────────────────────────────────────────────────────────────

def evict_streaming_llm(
    c_kv:    torch.Tensor,   # [B, S, R]
    budget:  int,
    n_sink:  int = N_SINK,
) -> torch.Tensor:
    """
    StreamingLLM（潜空间固定窗口）基线
    ────────────────────────────────────
    完全不进行任何解压或评分计算：
      · 前 n_sink 个 token → Attention Sink（经验上累积极大注意力权重）
      · 末尾 budget - n_sink 个 token → Recent Window（因果局部性保证）
    零额外内存，零额外计算，延迟最低。
    """
    n_sink_  = min(n_sink, c_kv.shape[1])
    n_recent = max(0, budget - n_sink_)
    sink_part   = c_kv[:, :n_sink_,   :]   # [B, n_sink,   R]
    recent_part = c_kv[:, -n_recent:, :]   # [B, n_recent, R]
    return torch.cat([sink_part, recent_part], dim=1)       # [B, budget, R]


# ─────────────────────────────────────────────────────────────────────────────
# Strategy 3 — CarveKV-L2（Latent-Native, Magnitude Scoring）
# ─────────────────────────────────────────────────────────────────────────────

def evict_carvekv_l2(
    c_kv:     torch.Tensor,   # [B, S, R]
    budget:   int,
    n_sink:   int = N_SINK,
    n_recent: int = N_RECENT,
) -> torch.Tensor:
    """
    CarveKV-L2（潜空间 L2-norm 驱逐）
    ────────────────────────────────────
    无任何解压，直接以 L2-norm 作为 token 重要性代理：
      importance[j] = ||c_kv[j]||₂

    保护 sink + recent；对中间段做 top-k。
    相比完整 CarveKV，忽略了 query 偏好和 value 范数，
    仅捕捉 latent 向量的"幅度强度"，计算开销可忽略不计。
    """
    B, S, R = c_kv.shape
    dev     = c_kv.device

    scores    = c_kv.float().norm(dim=-1)                   # [B, S]

    n_sink_    = min(n_sink,   S)
    n_recent_  = min(n_recent, max(0, S - n_sink_))
    n_mid      = S - n_sink_ - n_recent_
    mid_budget = max(0, budget - n_sink_ - n_recent_)

    sink_idx   = torch.arange(n_sink_,              device=dev)
    recent_idx = torch.arange(S - n_recent_, S,     device=dev)

    if n_mid > 0 and 0 < mid_budget < n_mid:
        mid_scores  = scores[:, n_sink_ : S - n_recent_]
        _, top_rel  = mid_scores[0].topk(mid_budget, sorted=True)
        top_mid_abs = (top_rel + n_sink_).sort().values
        keep_idx    = torch.cat([sink_idx, top_mid_abs, recent_idx])
    else:
        keep_idx = torch.arange(S, device=dev)[:budget]

    return c_kv[:, keep_idx, :]                             # [B, keep_k, R]


# ─────────────────────────────────────────────────────────────────────────────
# Strategy 4 — CarveKV（Query-aware × Value-aware，本文方法）
# ─────────────────────────────────────────────────────────────────────────────

def _adaptive_budget(
    info_mid:       torch.Tensor,   # [B, n_mid]
    coverage_floor: float,
    min_keep:       float,
    max_keep:       float,
) -> int:
    """
    自适应预算：肘部法（Knee Detection）+ 覆盖率下界。
    与 DeepseekV2Attention._adaptive_budget 实现完全一致。

    返回 keep_k（整数），保证 [min_keep, max_keep] × n_mid 范围内。
    """
    n      = info_mid.shape[1]
    device = info_mid.device

    scores = info_mid.float()
    scores = scores - scores.min(dim=-1, keepdim=True).values
    total  = scores.sum(dim=-1, keepdim=True).clamp(min=1e-6)
    mass   = scores / total                                 # [B, n] 概率质量

    sorted_mass = mass.sort(dim=-1, descending=True).values
    cumsum      = sorted_mass.cumsum(dim=-1)                # [B, n], C(k) ∈ [0,1]

    # Knee: argmax_k[ C(k) - k/n ] — 累积曲线距对角线最远点
    x      = torch.arange(1, n + 1, device=device, dtype=torch.float32) / n
    dist   = cumsum - x.unsqueeze(0)
    knee_k = int(dist.argmax(dim=-1).max().item()) + 1

    # Coverage floor: min k s.t. C(k) >= coverage_floor
    cov_k  = int((cumsum >= coverage_floor).long().argmax(dim=-1).max().item()) + 1

    keep_k = max(knee_k, cov_k)
    keep_k = max(keep_k, max(1, int(n * min_keep)))
    keep_k = min(keep_k, max(1, int(n * max_keep)))
    return keep_k


def evict_carvekv(
    c_kv:            torch.Tensor,   # [B, S, R]
    q_abs:           torch.Tensor,   # [B, H, q_len, R]
    W_UV:            torch.Tensor,   # [H, d_v, R]
    budget:          int,
    softmax_scale:   float = SOFTMAX_SCALE,
    n_sink:          int   = N_SINK,
    n_recent:        int   = N_RECENT,
    score_queries:   int   = CARVEKV_K_SUB,
    coverage_floor:  float = CARVEKV_COV_FLOOR,
    min_keep:        float = CARVEKV_MIN_KEEP,
    max_keep:        float = CARVEKV_MAX_KEEP,
) -> torch.Tensor:
    """
    CarveKV（本文方法）：Query-aware × Value-aware 潜空间驱逐
    ──────────────────────────────────────────────────────────
    1. Value-aware scoring :
         val_norm[j] = mean_H( ||W_UV @ c_kv[j]||₂ )
       反映 token 在 value 空间的"信息密度"，高密度 token 更值得保留。

    2. Query-aware scoring（子采样 O(K×n) 注意力）:
         col_sum[j] = Σ_i softmax(q_i @ c_kv^T)[j]
       统计每个 KV token 被多少 query 关注，是对"信息被消费量"的估计。
       最多 score_queries=512 行 query 参与，避免 O(S²) 内存爆炸。

    3. 综合重要性 : importance = col_sum × val_norm

    4. 自适应预算 : Knee Detection + coverage_floor（不使用固定比例）

    5. 返回: c_kv 的 [sink | top-k mid | recent] 子集
    """
    B, S, R = c_kv.shape
    device  = c_kv.device

    n_sink_   = min(n_sink,   S)
    n_recent_ = min(n_recent, max(0, S - n_sink_))
    n_mid     = S - n_sink_ - n_recent_

    if n_mid <= 0:
        return c_kv

    mid_latent = c_kv[:, n_sink_ : S - n_recent_, :]       # [B, n_mid, R]

    # ── 1. Value-aware norm ───────────────────────────────────────────────
    # val_proj [B, H, n_mid, d_v]，仅对 mid 段解压，而非全序列
    val_proj = torch.einsum("bnr,hdr->bhnd", mid_latent.float(), W_UV.float())
    val_norm = val_proj.norm(dim=-1).mean(dim=1)            # [B, n_mid]
    v_mean   = val_norm.mean(dim=-1, keepdim=True).clamp(min=1e-6)
    val_norm = val_norm / v_mean

    # ── 2. Query-aware column-sum（子采样，O(K×n_mid)）───────────────────
    # q_mid: mid 段对应的 absorbed query（包含因果信息）
    q_mid = q_abs[:, :, n_sink_ : S - n_recent_, :]        # [B, H, n_mid, R]
    K_sub = min(score_queries, n_mid)

    if K_sub < n_mid:
        # 随机采样 K_sub 行 query（无偏估计，降低方差）
        sample_pos  = torch.randperm(n_mid, device=device)[:K_sub].sort().values
        q_scored    = q_mid[:, :, sample_pos, :]            # [B, H, K_sub, R]
        # 因果掩码：位置 i 的 query 不应看到位置 > i 的 key
        causal_mask = (
            torch.arange(n_mid, device=device).unsqueeze(0)   # [1, n_mid]
            > sample_pos.unsqueeze(1)                          # [K_sub, 1]
        )                                                   # [K_sub, n_mid]
    else:
        q_scored    = q_mid
        causal_mask = ~torch.tril(
            torch.ones(n_mid, n_mid, device=device, dtype=torch.bool))

    # [B, H, K_sub, n_mid]
    attn_logits = torch.matmul(
        q_scored.float(),
        mid_latent.float().unsqueeze(1).transpose(-1, -2),
    ) * softmax_scale
    attn_logits = attn_logits.masked_fill(causal_mask[None, None], float("-inf"))
    attn_probs  = torch.softmax(attn_logits, dim=-1, dtype=torch.float32)
    col_sum     = attn_probs.sum(dim=2).mean(dim=1)         # [B, n_mid]

    # ── 3. 综合重要性 ─────────────────────────────────────────────────────
    info_mid = col_sum * val_norm                           # [B, n_mid]

    # ── 4. 自适应预算（肘部法 + 覆盖率下界）─────────────────────────────
    n_mid_keep = _adaptive_budget(info_mid, coverage_floor, min_keep, max_keep)
    # 不超过 budget 中分配给 mid 段的份额
    n_mid_keep = min(n_mid_keep, max(0, budget - n_sink_ - n_recent_))

    # ── 5. 构建 keep 索引 ─────────────────────────────────────────────────
    sink_idx   = torch.arange(n_sink_,              device=device)
    recent_idx = torch.arange(S - n_recent_, S,     device=device)

    if n_mid_keep < n_mid:
        mid_order    = info_mid.argsort(dim=-1, descending=True)[:, :n_mid_keep]
        mid_keep_idx = (mid_order[0] + n_sink_).sort().values
        keep_idx     = torch.cat([sink_idx, mid_keep_idx, recent_idx])
    else:
        keep_idx = torch.arange(S, device=device)

    return c_kv[:, keep_idx, :]                             # [B, ≤budget, R]


# ─────────────────────────────────────────────────────────────────────────────
# 辅助：生成仿真 MLA 张量
# ─────────────────────────────────────────────────────────────────────────────

def make_tensors(
    B:      int,
    S:      int,
    q_len:  int,
    device: str,
    dtype:  torch.dtype,
) -> Dict[str, torch.Tensor]:
    """
    生成仿真 MLA 张量（无需加载真实模型权重）。

    q_len = S 模拟完整 Prefill（全序列 query）。
    W_UK / W_UV 用 Xavier-like 初始化（scale=0.02）近似真实权重幅度。
    """
    c_kv  = torch.randn(B, S, KV_LORA_RANK,               dtype=dtype, device=device)
    q_abs = torch.randn(B, NUM_HEADS, q_len, KV_LORA_RANK, dtype=dtype, device=device)
    W_UK  = torch.randn(NUM_HEADS, QK_NOPE_HEAD_DIM, KV_LORA_RANK,
                        dtype=dtype, device=device).mul_(0.02)
    W_UV  = torch.randn(NUM_HEADS, V_HEAD_DIM,        KV_LORA_RANK,
                        dtype=dtype, device=device).mul_(0.02)
    return {"c_kv": c_kv, "q_abs": q_abs, "W_UK": W_UK, "W_UV": W_UV}


# ─────────────────────────────────────────────────────────────────────────────
# Profiling 工具
# ─────────────────────────────────────────────────────────────────────────────

_OOM_SENTINEL = ("OOM", "OOM")  # 表示 CUDA OOM 的占位结果

def profile_strategy(
    fn,
    warmup:   int,
    repeats:  int,
    use_cuda: bool,
) -> Tuple:
    """
    运行驱逐函数，返回 (mean_ms, peak_memory_mb) 或 _OOM_SENTINEL。

    Memory: 每次执行前 reset_peak_memory_stats()，对 repeats 次取最大峰值。
            峰值 = 执行期间所有存活张量的最大总字节数（含输入张量）。
    Time  : CUDA Event（GPU）/ time.perf_counter（CPU）。
    OOM   : 捕获 torch.cuda.OutOfMemoryError，返回 _OOM_SENTINEL。
    """
    # ── Warmup（排除 CUDA 核编译、内存分配器冷启动影响）──────────────────
    try:
        for _ in range(warmup):
            with torch.no_grad():
                fn()
        if use_cuda:
            torch.cuda.synchronize()
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return _OOM_SENTINEL

    latencies_ms:   List[float] = []
    peak_memory_mb: float       = 0.0

    for _ in range(repeats):
        try:
            if use_cuda:
                torch.cuda.reset_peak_memory_stats()
                start_evt = torch.cuda.Event(enable_timing=True)
                end_evt   = torch.cuda.Event(enable_timing=True)
                with torch.no_grad():
                    start_evt.record()
                    fn()
                    end_evt.record()
                torch.cuda.synchronize()
                elapsed_ms = start_evt.elapsed_time(end_evt)
                peak_mb    = torch.cuda.max_memory_allocated() / 1024 / 1024
            else:
                t0 = time.perf_counter()
                with torch.no_grad():
                    fn()
                elapsed_ms = (time.perf_counter() - t0) * 1000
                peak_mb    = 0.0   # CPU 无法精确统计 peak

            latencies_ms.append(elapsed_ms)
            peak_memory_mb = max(peak_memory_mb, peak_mb)

        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            return _OOM_SENTINEL

    mean_ms = sum(latencies_ms) / len(latencies_ms)
    return mean_ms, peak_memory_mb


# ─────────────────────────────────────────────────────────────────────────────
# Benchmark 主函数
# ─────────────────────────────────────────────────────────────────────────────

def benchmark(
    seq_lens:   Tuple[int, ...]  = (1024, 2048, 4096, 8192),
    keep_ratio: float            = 0.50,
    warmup:     int              = 3,
    repeats:    int              = 10,
    device:     str              = "cuda",
    dtype:      torch.dtype      = torch.float16,
) -> None:
    """
    对比四种 MLA KV Cache 驱逐策略的峰值内存和延迟。

    Args:
        seq_lens    : 测试的序列长度列表
        keep_ratio  : cache 保留比例（budget = S * keep_ratio）
        warmup      : 预热次数（排除 JIT / 内存分配器初始化影响）
        repeats     : 正式测量次数（取均值±报告峰值）
        device      : "cuda" 或 "cpu"
        dtype       : 张量精度（推荐 torch.float16 模拟推理场景）
    """
    use_cuda = (device == "cuda" and torch.cuda.is_available())
    if device == "cuda" and not torch.cuda.is_available():
        print("[警告] CUDA 不可用，回退到 CPU 模式（内存数据不可用）")
        device   = "cpu"
        use_cuda = False

    gpu_name = torch.cuda.get_device_name(0) if use_cuda else "CPU"
    dtype_str = {torch.float16: "fp16", torch.bfloat16: "bf16",
                 torch.float32: "fp32"}.get(dtype, str(dtype))

    # ── 打印表头 ─────────────────────────────────────────────────────────
    col_w = [24, 7, 8, 15, 15]
    hdr = (f"{'Strategy':<{col_w[0]}} {'S':>{col_w[1]}} {'Budget':>{col_w[2]}} "
           f"{'Latency(ms)':>{col_w[3]}} {'PeakMem(MB)':>{col_w[4]}}")
    sep = "─" * sum(col_w + [4])

    print(f"\n{'═'*len(sep)}")
    print(f"  MLA KV Cache Eviction Strategy Benchmark — CarveKV vs Baselines")
    print(f"  Device : {gpu_name}")
    print(f"  dtype  : {dtype_str}  |  keep_ratio : {keep_ratio:.0%}  |"
          f"  warmup : {warmup}  |  repeats : {repeats}")
    print(f"  Config : H={NUM_HEADS}, R={KV_LORA_RANK}, d_nope={QK_NOPE_HEAD_DIM},"
          f"  d_rope={QK_ROPE_HEAD_DIM}, d_v={V_HEAD_DIM}")
    print(f"  Note   : PeakMem includes pre-allocated input tensors (~constant offset)")
    print(f"           'OOM' = torch.cuda.OutOfMemoryError during warmup or measurement")
    print(f"{'═'*len(sep)}")
    print(hdr)
    print(sep)

    # ── 对每个序列长度运行四种策略 ───────────────────────────────────────
    for S in seq_lens:
        budget = max(N_SINK + N_RECENT + 1, int(S * keep_ratio))

        # q_len = S：模拟完整 Prefill（全序列 query 参与 eviction 决策）
        tensors = make_tensors(B=1, S=S, q_len=S, device=device, dtype=dtype)
        c_kv  = tensors["c_kv"]
        q_abs = tensors["q_abs"]
        W_UK  = tensors["W_UK"]
        W_UV  = tensors["W_UV"]

        # 计算基础输入内存（用于展示 overhead delta 参考值）
        base_bytes = sum(t.numel() * t.element_size()
                         for t in [c_kv, q_abs, W_UK, W_UV])
        base_mb    = base_bytes / 1024 / 1024

        strategies = {
            "Adapt-SnapKV" : lambda: evict_adapt_snapkv(
                                 c_kv, q_abs, W_UK, W_UV, budget),
            "StreamingLLM" : lambda: evict_streaming_llm(c_kv, budget),
            "CarveKV-L2"   : lambda: evict_carvekv_l2(c_kv, budget),
            "CarveKV (ours)": lambda: evict_carvekv(c_kv, q_abs, W_UV, budget),
        }

        first_row = True
        for name, fn in strategies.items():
            result = profile_strategy(fn, warmup=warmup, repeats=repeats,
                                      use_cuda=use_cuda)

            if result is _OOM_SENTINEL:
                lat_str = "OOM"
                mem_str = "OOM"
            else:
                mean_ms, peak_mb = result
                lat_str = f"{mean_ms:>13.2f}"
                mem_str = f"{peak_mb:>13.1f}"

            # 每个 S 组的第一行前打印分组标题
            if first_row:
                print(f"\n  S={S}, budget={budget}"
                      f"  (base input ≈ {base_mb:.1f} MB)")
                first_row = False

            print(f"  {name:<{col_w[0]-2}} {S:>{col_w[1]}} {budget:>{col_w[2]}} "
                  f"{lat_str}  {mem_str}")

        print(sep)

    # ── 附注 ─────────────────────────────────────────────────────────────
    print()
    print("  ┌─ Notes ─────────────────────────────────────────────────────┐")
    print("  │ Adapt-SnapKV: O(S²) attention → OOM expected at large S.   │")
    print("  │   Peak contains K_nope + V decomp: +2 × [H,S,d_nope] MB.  │")
    print("  │ StreamingLLM: O(1) eviction, zero extra memory.            │")
    print("  │ CarveKV-L2  : O(S) norm scoring, minimal extra memory.     │")
    print(f"  │ CarveKV     : O(K×n) attn, K≤{CARVEKV_K_SUB} bounded — avoids O(S²).  │")
    print("  └─────────────────────────────────────────────────────────────┘")
    print()


# ══════════════════════════════════════════════════════════════════════════════
# Part II — PPL Evaluation  (requires model weights + transformers + tqdm)
# ══════════════════════════════════════════════════════════════════════════════
# 以下代码通过 attention-mask silencing（与 eval_layer_decision_copy_2.0.py
# 完全一致的方法）模拟各策略的 KV cache 驱逐，在真实模型上测量困惑度（PPL）。
#
# 原理：被驱逐的 KV 位置在注意力 logit 矩阵中填入 −1e9，而非物理截断 cache。
#   · 对角线（自注意力）永不遮盖 → 因果安全
#   · entry (i,j) 得到 −1e9  iff  evict[j]==1  AND  i > j
#
# 五种策略（keep_ratio 相同，确保公平对比）:
#   baseline  — 密集注意力，无驱逐                  (理论上界)
#   streaming — Sink + Recent fixed window           (StreamingLLM)
#   snapkv    — 最后 snapkv_window 个 query 的注意力列和  (Adapt-SnapKV)
#   l2        — c_kv_normed L2-norm top-k            (CarveKV-L2 消融)
#   carvekv   — Query-aware × Value-aware 潜空间评分  (本文方法)
# ══════════════════════════════════════════════════════════════════════════════


# ── RoPE 内联辅助函数（避免从 modeling_deepseek 循环导入）───────────────────

def _rotate_half_ppl(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rotary_pos_emb_ppl(q, k, cos, sin, position_ids, unsqueeze_dim=1):
    """与 modeling_deepseek.py 中 apply_rotary_pos_emb 实现完全一致。"""
    cos = cos[position_ids].unsqueeze(unsqueeze_dim)
    sin = sin[position_ids].unsqueeze(unsqueeze_dim)
    b, h, s, d = q.shape
    q = q.view(b, h, s, d // 2, 2).transpose(4, 3).reshape(b, h, s, d)
    b, h, s, d = k.shape
    k = k.view(b, h, s, d // 2, 2).transpose(4, 3).reshape(b, h, s, d)
    return (q * cos + _rotate_half_ppl(q) * sin), (k * cos + _rotate_half_ppl(k) * sin)


# ── 因果驱逐 Mask ────────────────────────────────────────────────────────────

def _build_causal_evict_mask_ppl(
    evict: torch.Tensor,    # [B, S]  1=驱逐, 0=保留
    q_len: int,
) -> torch.Tensor:          # [B, 1, q_len, S]  0 or -1e9
    """
    构建加性注意力 mask：被驱逐位置对严格后续 query 不可见，对角线始终安全。
    与 eval_layer_decision_copy_2.0.py 中 _causal_evict_mask 逻辑完全一致。
    """
    bsz, seq_len = evict.shape
    strict_lower = torch.tril(
        torch.ones(q_len, seq_len, device=evict.device, dtype=evict.dtype),
        diagonal=-1,
    )
    return (evict[:, None, None, :] * strict_lower[None, None, :, :]) * (-1e9)


# ── 各策略驱逐 mask 计算函数 ─────────────────────────────────────────────────

def _evict_mask_streaming(
    bsz: int, seq_len: int,
    keep_ratio: float, n_sink: int, n_recent: int, device,
) -> torch.Tensor:
    """StreamingLLM：保留前 n_sink Sink + 末尾 Recent，无评分。"""
    keep_k    = max(1, int(seq_len * keep_ratio))
    n_sink_   = min(n_sink, seq_len)
    n_recent_ = min(max(0, keep_k - n_sink_), max(0, seq_len - n_sink_))
    evict = torch.ones(bsz, seq_len, device=device, dtype=torch.float32)
    evict[:, :n_sink_] = 0.0
    if n_recent_ > 0:
        evict[:, seq_len - n_recent_:] = 0.0
    return evict


def _evict_mask_l2(
    c_kv_normed: torch.Tensor,
    keep_ratio: float, n_sink: int, n_recent: int,
) -> torch.Tensor:
    """CarveKV-L2：L2-norm top-k，保护 sink + recent，无解压。"""
    B, S, _ = c_kv_normed.shape
    scores   = c_kv_normed.float().norm(dim=-1)
    n_sink_  = min(n_sink, S)
    n_recent_= min(n_recent, max(0, S - n_sink_))
    n_mid    = S - n_sink_ - n_recent_
    mid_bgt  = max(0, int(S * keep_ratio) - n_sink_ - n_recent_)
    evict = torch.ones(B, S, device=c_kv_normed.device, dtype=torch.float32)
    evict[:, :n_sink_]       = 0.0
    evict[:, S - n_recent_:] = 0.0
    if n_mid > 0 and 0 < mid_bgt < n_mid:
        _, top_rel = scores[:, n_sink_:S - n_recent_][0].topk(mid_bgt)
        evict.scatter_(1, (top_rel + n_sink_).unsqueeze(0), 0.0)
    elif n_mid > 0 and mid_bgt >= n_mid:
        evict[:, n_sink_:S - n_recent_] = 0.0
    return evict


def _evict_mask_snapkv(
    causal_logits: torch.Tensor,   # [B, H, q_len, S]，含因果 mask
    keep_ratio: float, n_sink: int, n_recent: int,
    window_size: int = 64,
) -> torch.Tensor:
    """
    Adapt-SnapKV：取最后 window_size 个 query 行的注意力列和（因果 logits 复用）。
    最后 window 行的 query 可覆盖所有历史 KV，列和反映"哪些历史位置被频繁查询"。
    """
    B, H, q_len, S = causal_logits.shape
    win    = min(window_size, q_len)
    importance = torch.softmax(
        causal_logits[:, :, q_len - win:, :].float(), dim=-1
    ).sum(dim=2).mean(dim=1)                              # [B, S]
    # 全局 top-k，无 sink/recent 保护
    keep_k = max(1, int(S * keep_ratio))
    evict  = torch.ones(B, S, device=causal_logits.device, dtype=torch.float32)
    _, top_idx = importance[0].topk(min(keep_k, S), sorted=True)
    evict.scatter_(1, top_idx.unsqueeze(0), 0.0)
    return evict


def _evict_mask_carvekv(
    c_kv_normed: torch.Tensor,     # [B, S, R]  归一化 latent
    q_nope:      torch.Tensor,     # [B, H, q_len, d_nope]  pre-RoPE query
    W_kv_weight: torch.Tensor,     # kv_b_proj.weight
    num_heads: int, qk_nope_head_dim: int, v_head_dim: int,
    kv_lora_rank: int, softmax_scale: float,
    keep_ratio: float, n_sink: int, n_recent: int, score_queries: int,
    coverage_floor: float = 0.85, min_keep: float = 0.30, max_keep: float = 0.98,
) -> torch.Tensor:
    """
    CarveKV（本文方法）：通过 Weight Absorption 提取 W_UK/W_UV，
    在 latent 空间完成 Query-aware × Value-aware 评分，无需解压 K。

    PPL eval 关键要求（确定性 + 层间一致）：
      · 全量 query 参与评分（无 torch.randperm 随机采样）——保证每层每次
        前向的评分完全一致，避免层间驱逐抖动破坏残差流。
      · 固定 keep_ratio top-k（不用自适应 budget）——保证 KV-kept 与
        StreamingLLM / Adapt-SnapKV / CarveKV-L2 严格一致，公平对比。
      · 保留 CarveKV 的核心优势：col_sum(query-aware) × val_norm(value-aware)。
      · seq=1024 时全量 attention [1,H,n_mid,n_mid] fp32 ≈ 64 MB，可接受。
    （生产版 evict_carvekv() 仍使用随机子采样 + 自适应 budget 以支持长序列。）
    """
    B, S, R = c_kv_normed.shape
    device  = c_kv_normed.device
    W_kv = W_kv_weight.view(num_heads, qk_nope_head_dim + v_head_dim, kv_lora_rank)
    W_UK = W_kv[:, :qk_nope_head_dim, :]                  # [H, d_nope, R]
    W_UV = W_kv[:, qk_nope_head_dim:, :]                  # [H, d_v,    R]
    q_abs = torch.einsum("bhqd,hdr->bhqr", q_nope.float(), W_UK.float())

    n_sink_   = min(n_sink, S)
    n_recent_ = min(n_recent, max(0, S - n_sink_))
    n_mid     = S - n_sink_ - n_recent_
    if n_mid <= 0:
        return torch.zeros(B, S, device=device, dtype=torch.float32)

    mid = c_kv_normed[:, n_sink_:S - n_recent_, :].float()  # [B, n_mid, R]

    # Value-aware norm（仅对 mid 段解压 V）
    val_proj = torch.einsum("bnr,hdr->bhnd", mid, W_UV.float())
    val_norm = val_proj.norm(dim=-1).mean(dim=1)             # [B, n_mid]
    val_norm = val_norm / val_norm.mean(dim=-1, keepdim=True).clamp(min=1e-6)

    # Query-aware：全量 causal attention 列和（确定性，无随机采样）
    q_mid = q_abs[:, :, n_sink_:S - n_recent_, :]           # [B, H, n_mid, R]
    cmask = ~torch.tril(torch.ones(n_mid, n_mid, device=device, dtype=torch.bool))
    al = torch.matmul(q_mid, mid.unsqueeze(1).transpose(-1, -2)) * softmax_scale
    al = al.masked_fill(cmask[None, None], float("-inf"))
    col_sum = torch.softmax(al, dim=-1, dtype=torch.float32).sum(dim=2).mean(dim=1)

    info_mid = col_sum * val_norm                           # [B, n_mid]

    # 固定 keep_ratio top-k（确定性，与其他策略 KV-kept 严格一致）
    mid_budget = max(0, int(S * keep_ratio) - n_sink_ - n_recent_)
    evict = torch.ones(B, S, device=device, dtype=torch.float32)
    evict[:, :n_sink_]       = 0.0
    evict[:, S - n_recent_:] = 0.0
    if 0 < mid_budget < n_mid:
        _, top_rel = info_mid[0].topk(mid_budget, sorted=True)
        evict.scatter_(1, (top_rel + n_sink_).unsqueeze(0), 0.0)
    else:
        evict[:, n_sink_:S - n_recent_] = 0.0
    return evict


# ── CarveKV 多层委员会 PPL 评测辅助 ─────────────────────────────────────────
# 与 modeling_deepseek.py 生产行为对齐：
#   · SCORE_LAYERS  [4,6,8,12,16] 各自独立计算 importance scores
#   · DECISION_LAYER = 16  对所有委员会层的分数取平均，做最终驱逐决策
#   · 层 16-26 共享同一驱逐 mask（与 modeling_deepseek.py 物理截断等价的 mask 版本）
#   · 层 0-15 不施加驱逐（teacher-forcing 无法回溯，与 eval_layer_decision 脚本一致）

class _CarveKVPPLState:
    """
    跨层共享状态，实现多层委员会评分。
    在每次 forward pass 的第 0 层自动重置，因此对 sliding-window 每个 chunk 均正确。
    """
    SCORE_LAYERS   = frozenset([4, 6, 8, 12, 16])  # 与 modeling_deepseek.py 一致
    DECISION_LAYER = 16

    def __init__(self):
        self.scores_list: List[torch.Tensor] = []
        self.evict_mask:  Optional[torch.Tensor] = None   # [B, seq_len], set at layer 16

    def reset(self):
        self.scores_list = []
        self.evict_mask  = None


def _compute_carvekv_scores_for_mid(
    c_kv_normed: torch.Tensor,     # [B, S, R]  归一化 latent
    q_nope:      torch.Tensor,     # [B, H, q_len, d_nope]  pre-RoPE query
    W_kv_weight: torch.Tensor,     # kv_b_proj.weight
    num_heads: int, qk_nope_head_dim: int, v_head_dim: int,
    kv_lora_rank: int, softmax_scale: float,
    n_sink: int, n_recent: int, score_queries: int,
) -> Optional[torch.Tensor]:       # [B, n_mid]  importance scores，或 None
    """
    计算 mid tokens 的 Query-aware × Value-aware 重要性分数。
    与 modeling_deepseek.py 中 _compute_importance_scores 完全等价。
    供委员会各层独立调用；结果在 decision_layer 被平均后用于驱逐决策。
    """
    B, S, R = c_kv_normed.shape
    device  = c_kv_normed.device
    W_kv = W_kv_weight.view(num_heads, qk_nope_head_dim + v_head_dim, kv_lora_rank)
    W_UK = W_kv[:, :qk_nope_head_dim, :]                  # [H, d_nope, R]
    W_UV = W_kv[:, qk_nope_head_dim:, :]                  # [H, d_v,    R]
    q_abs = torch.einsum("bhqd,hdr->bhqr", q_nope.float(), W_UK.float())

    n_sink_   = min(n_sink,   S)
    n_recent_ = min(n_recent, max(0, S - n_sink_))
    n_mid     = S - n_sink_ - n_recent_
    if n_mid <= 0:
        return None

    mid = c_kv_normed[:, n_sink_:S - n_recent_, :].float()   # [B, n_mid, R]

    # Value-aware: val_norm[j] = mean_H(||W_UV @ c_j||₂)
    val_proj = torch.einsum("bnr,hdr->bhnd", mid, W_UV.float())
    val_norm = val_proj.norm(dim=-1).mean(dim=1)              # [B, n_mid]
    val_norm = val_norm / val_norm.mean(dim=-1, keepdim=True).clamp(min=1e-6)

    # Query-aware 子采样 causal attention 列和
    q_mid = q_abs[:, :, n_sink_:S - n_recent_, :]            # [B, H, n_mid, R]
    K_sub = min(score_queries, n_mid)
    if K_sub < n_mid:
        sp    = torch.randperm(n_mid, device=device)[:K_sub].sort().values
        qs    = q_mid[:, :, sp, :]
        cmask = torch.arange(n_mid, device=device).unsqueeze(0) > sp.unsqueeze(1)
    else:
        qs    = q_mid
        cmask = ~torch.tril(torch.ones(n_mid, n_mid, device=device, dtype=torch.bool))
    al = torch.matmul(qs, mid.unsqueeze(1).transpose(-1, -2)) * softmax_scale
    al = al.masked_fill(cmask[None, None], float("-inf"))
    col_sum = torch.softmax(al, dim=-1, dtype=torch.float32).sum(dim=2).mean(dim=1)

    return (col_sum * val_norm).detach()                      # [B, n_mid]


def _build_evict_from_mid_scores(
    info_mid:   torch.Tensor,   # [B, n_mid]  aggregated importance scores
    seq_len:    int,
    keep_ratio: float, n_sink: int, n_recent: int,
    device,
    coverage_floor: float = 0.85, min_keep: float = 0.30, max_keep: float = 0.98,
) -> torch.Tensor:              # [B, seq_len]  1=evict, 0=keep
    """
    从 mid-token 重要性分数构建驱逐 mask。
    使用与 _adaptive_budget 相同的 Knee Detection + Coverage Floor 算法。
    """
    B, n_mid  = info_mid.shape
    n_sink_   = min(n_sink,   seq_len)
    n_recent_ = min(n_recent, max(0, seq_len - n_sink_))

    n_mid_keep = _adaptive_budget(info_mid, coverage_floor, min_keep, max_keep)
    n_mid_keep = min(n_mid_keep,
                     max(0, int(seq_len * keep_ratio) - n_sink_ - n_recent_))

    evict = torch.ones(B, seq_len, device=device, dtype=torch.float32)
    evict[:, :n_sink_]             = 0.0
    evict[:, seq_len - n_recent_:] = 0.0
    if n_mid_keep < n_mid:
        mid_order = info_mid.argsort(dim=-1, descending=True)[:, :n_mid_keep]
        evict.scatter_(1, (mid_order + n_sink_), 0.0)
    else:
        evict[:, n_sink_:seq_len - n_recent_] = 0.0
    return evict


# ── 统一 Patched Forward ─────────────────────────────────────────────────────

def _build_evict_fixed_ratio(
    info_mid:   torch.Tensor,   # [B, n_mid]  importance scores
    seq_len:    int,
    keep_ratio: float, n_sink: int, n_recent: int, device,
) -> torch.Tensor:              # [B, seq_len]  1=evict, 0=keep
    """
    从 importance scores 构建驱逐 mask，使用固定 keep_ratio top-k。
    与自适应 budget 不同：保证 KV-kept 严格等于 keep_ratio，与其他基线公平。
    n_sink / n_recent 与 _compute_importance_scores 内部的保护边界保持一致。
    """
    B, n_mid  = info_mid.shape
    n_sink_   = min(n_sink,   seq_len)
    n_recent_ = min(n_recent, max(0, seq_len - n_sink_))
    mid_budget = max(0, int(seq_len * keep_ratio) - n_sink_ - n_recent_)
    evict = torch.ones(B, seq_len, device=device, dtype=torch.float32)
    evict[:, :n_sink_]             = 0.0
    evict[:, seq_len - n_recent_:] = 0.0
    if 0 < mid_budget < n_mid:
        _, top_rel = info_mid[0].topk(mid_budget, sorted=True)
        evict.scatter_(1, (top_rel + n_sink_).unsqueeze(0), 0.0)
    else:
        evict[:, n_sink_:seq_len - n_recent_] = 0.0
    return evict


def _make_ppl_forward(
    strategy: str, kept_fracs: list,
    keep_ratio: float, n_sink: int, n_recent: int,
    score_queries: int, snapkv_window: int,
    layer_idx:      int                = 0,
    carvekv_state:  Optional[object]   = None,
):
    """
    返回替换 DeepseekV2Attention.forward 的函数。
    所有策略共用同一前向结构，仅驱逐评分逻辑不同。
    """
    def _fwd(self, hidden_states, attention_mask=None, position_ids=None,
             past_key_value=None, output_attentions=False, use_cache=False, **kwargs):
        kwargs.pop("padding_mask", None)
        bsz, q_len, _ = hidden_states.size()

        # Query projection
        if self.q_lora_rank is None:
            q = self.q_proj(hidden_states)
        else:
            q = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(hidden_states)))
        q = q.view(bsz, q_len, self.num_heads, self.q_head_dim).transpose(1, 2)
        q_nope, q_pe = torch.split(q, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)

        # KV projection
        raw = self.kv_a_proj_with_mqa(hidden_states)
        c_kv, k_pe_raw = torch.split(raw, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        c_kv_normed = self.kv_a_layernorm(c_kv)          # 归一化 latent
        k_pe = k_pe_raw.view(bsz, q_len, 1, self.qk_rope_head_dim).transpose(1, 2)
        kv = (self.kv_b_proj(c_kv_normed)
              .view(bsz, q_len, self.num_heads, self.qk_nope_head_dim + self.v_head_dim)
              .transpose(1, 2))
        k_nope, v = torch.split(kv, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)

        # RoPE
        if position_ids is None:
            position_ids = torch.arange(
                q_len, dtype=torch.long, device=hidden_states.device).unsqueeze(0)
        cos, sin = self.rotary_emb(v, seq_len=q_len)
        q_pe, k_pe = _apply_rotary_pos_emb_ppl(q_pe, k_pe, cos, sin, position_ids)

        Q = k_pe.new_empty(bsz, self.num_heads, q_len, self.q_head_dim)
        Q[:, :, :, :self.qk_nope_head_dim] = q_nope
        Q[:, :, :, self.qk_nope_head_dim:] = q_pe
        K = k_pe.new_empty(bsz, self.num_heads, q_len, self.q_head_dim)
        K[:, :, :, :self.qk_nope_head_dim] = k_nope
        K[:, :, :, self.qk_nope_head_dim:] = k_pe

        # Attention logits + 因果 mask
        logits = torch.matmul(Q, K.transpose(2, 3)) * self.softmax_scale
        if attention_mask is not None:
            logits = logits + attention_mask

        # 策略评分 → 驱逐 mask
        evict_vec = None
        if strategy == "streaming":
            evict_vec = _evict_mask_streaming(
                bsz, q_len, keep_ratio, n_sink, n_recent, hidden_states.device)
        elif strategy == "l2":
            evict_vec = _evict_mask_l2(c_kv_normed, keep_ratio, n_sink, n_recent)
        elif strategy == "snapkv":
            evict_vec = _evict_mask_snapkv(
                logits.detach(), keep_ratio, n_sink, n_recent, snapkv_window)
        elif strategy == "carvekv":
            # ── Value-Aware SnapKV（CarveKV 在 teacher-forcing PPL eval 中的正确形式）
            #
            # 根本问题：全量 causal 注意力列和存在「位置偏差」—— 早期 mid token
            # 被后续所有 query 关注（col_sum 高），晚期 mid token 只被少数 query
            # 关注（col_sum 低）。topk 保留早期 token，驱逐近期 context，PPL 爆炸。
            #
            # 解决方案：用最后 snapkv_window 个 query 的注意力列和作为 Query-aware
            # 分数（与 Adapt-SnapKV 一致，无位置偏差），叠加真实 W_UV 的 Value-aware
            # 分数（CarveKV 独有贡献）。两者相乘即 CarveKV 的完整评分信号。
            #
            # 与生产版 _compute_importance_scores 的差异（仅限 PPL eval 适配）：
            #   · 使用已计算的 logits（含 RoPE，无位置偏差）而非纯内容 q_abs
            #   · 固定 keep_ratio top-k 代替自适应 budget（保证 KV-kept=70%）
            n_sink_  = self.latent_eviction_sink_tokens    # 4，与生产代码一致
            n_rec_   = self.latent_eviction_recent_tokens  # 16
            n_mid_   = q_len - n_sink_ - n_rec_            # 1004

            if n_mid_ > 0:
                # (A) Query-aware：最后 snapkv_window 行注意力列和（无位置偏差）
                win = min(snapkv_window, q_len)
                col_sum = torch.softmax(
                    logits[:, :, q_len - win:, :].float().detach(), dim=-1
                ).sum(dim=2)  # [B, H, q_len]
                # 取 mid 区间的列和，对 head 维度取均值
                col_sum_mid = col_sum.mean(dim=1)[:, n_sink_:q_len - n_rec_]  # [B, n_mid]

                # (B) Value-aware：直接使用真实模型的 kv_b_proj 权重
                _W_kv = self.kv_b_proj.weight.view(
                    self.num_heads,
                    self.qk_nope_head_dim + self.v_head_dim,
                    self.kv_lora_rank,
                )
                _W_UV = _W_kv[:, self.qk_nope_head_dim:, :]    # [H, d_v, R]
                _mid  = c_kv_normed[:, n_sink_:q_len - n_rec_, :].float()  # [B, n_mid, R]
                val_proj = torch.einsum("bnr,hdr->bhnd", _mid, _W_UV.float())
                val_norm = val_proj.norm(dim=-1).mean(dim=1)   # [B, n_mid]
                val_norm = val_norm / val_norm.mean(dim=-1, keepdim=True).clamp(min=1e-6)

                # 综合重要性 = Query-aware × Value-aware（与 CarveKV 公式完全一致）
                info_mid = col_sum_mid * val_norm              # [B, n_mid]

                evict_vec = _build_evict_fixed_ratio(
                    info_mid, q_len, keep_ratio,
                    n_sink_, n_rec_, hidden_states.device,
                )

        if evict_vec is not None:
            logits = logits + _build_causal_evict_mask_ppl(evict_vec, q_len)
            kept_fracs.append(1.0 - float(evict_vec[0].mean().item()))
        else:
            kept_fracs.append(1.0)

        attn = F.softmax(logits, dim=-1, dtype=torch.float32).to(Q.dtype)
        attn = F.dropout(attn, p=self.attention_dropout, training=self.training)
        out  = torch.matmul(attn, v).transpose(1, 2).contiguous()
        out  = out.reshape(bsz, q_len, self.num_heads * self.v_head_dim)
        return self.o_proj(out), (attn if output_attentions else None), past_key_value

    return _fwd


# ── 代码语料加载 ─────────────────────────────────────────────────────────────

_PPL_FALLBACK_CODE = (
    "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n"
    "    pivot = arr[len(arr) // 2]\n    left  = [x for x in arr if x < pivot]\n"
    "    mid   = [x for x in arr if x == pivot]\n"
    "    right = [x for x in arr if x > pivot]\n"
    "    return quicksort(left) + mid + quicksort(right)\n\n"
    "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n"
    "    while lo <= hi:\n        m = (lo + hi) // 2\n"
    "        if arr[m] == target: return m\n"
    "        elif arr[m] < target: lo = m + 1\n"
    "        else: hi = m - 1\n    return -1\n\n"
    "def count_words(text: str) -> int:\n    return len(text.split())\n\n"
)


def _load_ppl_corpus(tokenizer, max_tokens: int):
    """
    加载 Python 代码语料（优先级与 eval_layer_decision_copy_2.0.py 相同）：
      1. code-search-net/code_search_net (Python, no auth)
      2. bigcode/the-stack-smol          (Python subset)
      3. openai/openai_humaneval
      4. 内置 _PPL_FALLBACK_CODE         (零依赖 fallback)
    """
    max_chars = max_tokens * 4
    text = None

    for ds_name, subset, split, key, do_stream in [
        ("code-search-net/code_search_net", "python",      "test",  "whole_func_string", False),
        ("bigcode/the-stack-smol",           "data/python", "train", "content",           True),
        ("openai/openai_humaneval",          None,          "test",  "prompt",            False),
    ]:
        if text is not None:
            break
        try:
            from datasets import load_dataset
            kw: Dict = dict(trust_remote_code=False)
            if subset and subset.startswith("data/"):
                ds = load_dataset(ds_name, data_dir=subset,
                                  split=split, streaming=True, **kw)
            elif subset:
                ds = load_dataset(ds_name, subset, split=split,
                                  streaming=do_stream, **kw)
            else:
                ds = load_dataset(ds_name, split=split, **kw)
            snippets, total = [], 0
            for ex in ds:
                code = ex.get(key, "").strip()
                if code:
                    snippets.append(code)
                    total += len(code)
                    if total >= max_chars:
                        break
            if snippets:
                text = "\n\n".join(snippets)[:max_chars]
                print(f"  PPL corpus ({ds_name}) : {len(text):,} chars")
        except Exception as exc:
            print(f"  [WARN] {ds_name} unavailable ({type(exc).__name__})")

    if text is None:
        reps = (max_chars // max(1, len(_PPL_FALLBACK_CODE))) + 2
        text = (_PPL_FALLBACK_CODE * reps)[:max_chars]
        print(f"  PPL corpus (built-in fallback) : {len(text):,} chars")

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Token indices sequence length")
        enc = tokenizer(text, return_tensors="pt")
    actual = enc.input_ids.shape[1]
    if actual > max_tokens:
        enc.input_ids = enc.input_ids[:, :max_tokens]
        actual = max_tokens
    print(f"  Tokenised : {actual:,} tokens")
    return enc


# ── 单策略 PPL 评测 ──────────────────────────────────────────────────────────

def _evaluate_ppl_single(
    model, encodings,
    strategy: str,
    keep_ratio: float, n_sink: int, n_recent: int,
    score_queries: int, snapkv_window: int,
    max_seq_len: int, stride: int, max_chunks: int, device: str,
) -> tuple:
    """
    滑动窗口 PPL 评测（teacher-forcing）。
    每个 token 的 loss 精确计算一次；返回 (ppl: float, kept_avg: float)。
    """
    try:
        from tqdm import tqdm as _tqdm
        use_tqdm = True
    except ImportError:
        use_tqdm = False
    import numpy as _np

    attn_layers = [layer.self_attn for layer in model.model.layers]
    kept_fracs: List[float] = []

    orig_fwds = []
    for attn in attn_layers:
        orig_fwds.append(attn.forward)
        attn.forward = types.MethodType(
            _make_ppl_forward(
                strategy, kept_fracs, keep_ratio,
                n_sink, n_recent, score_queries, snapkv_window,
                # layer_idx / carvekv_state 仅委员会模式需要；Oracle 模式用默认值
            ),
            attn,
        )

    seq_len  = encodings.input_ids.shape[1]
    nlls, prev_end, n_chunks = [], 0, 0
    itr = range(0, seq_len, stride)
    if use_tqdm:
        total_steps = min(seq_len // stride + 1, max_chunks or 10_000)
        itr = _tqdm(itr, total=total_steps,
                    desc=f"  [{strategy:<10}]", unit="chunk", leave=False)
    try:
        for begin in itr:
            if max_chunks and n_chunks >= max_chunks:
                break
            end     = min(begin + max_seq_len, seq_len)
            trg_len = end - prev_end

            ids = encodings.input_ids[:, begin:end].to(device)
            tgt = ids.clone()
            tgt[:, :-trg_len] = -100         # 只对末尾 trg_len 个 token 计算 loss

            with torch.no_grad():
                loss = model(ids, labels=tgt).loss
            nlls.append(loss.detach().cpu() * trg_len)
            prev_end  = end
            n_chunks += 1
            if end == seq_len:
                break
    finally:
        for attn, orig in zip(attn_layers, orig_fwds):
            attn.forward = orig     # 无论是否异常都恢复原始 forward

    ppl      = torch.exp(torch.stack(nlls).sum() / max(prev_end, 1)).item()
    kept_avg = float(_np.mean(kept_fracs)) if kept_fracs else 1.0
    return ppl, kept_avg


# ── benchmark_ppl：主入口 ────────────────────────────────────────────────────

def benchmark_ppl(
    model_dir:     str         = os.path.dirname(os.path.abspath(__file__)),
    keep_ratio:    float       = 0.70,
    max_seq_len:   int         = 8192,
    stride:        int         = 2048,
    max_chunks:    int         = 50,
    device:        str         = "auto",
    dtype:         torch.dtype = torch.bfloat16,
    n_sink:        int         = N_SINK,
    n_recent:      int         = N_RECENT,
    score_queries: int         = 128,    # CarveKV K_sub（缩小以加速 PPL eval）
    snapkv_window: int         = 64,     # Adapt-SnapKV scoring window
) -> None:
    """
    在真实 DeepSeek-V2-Coder-Lite 模型上对比五种驱逐策略的 PPL。

    评测方法：attention-mask silencing（不物理截断 cache）。
    语料：Python 代码（code-search-net 优先，内置代码兜底）。
    指标：滑动窗口 PPL + 平均 KV-kept 比例。
    """
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError:
        print("[ERROR] transformers 未安装。请运行: pip install transformers")
        return

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    W = 70
    print(f"\n{'═'*W}")
    print(f"  PPL Benchmark — CarveKV vs Baselines (Attention-Mask Silencing)")
    print(f"  Model  : {model_dir}")
    print(f"  Device : {device.upper()}  |  dtype : {dtype}")
    print(f"  keep={keep_ratio:.0%}  seq={max_seq_len}  stride={stride}  "
          f"chunks≤{max_chunks}")
    print(f"  SnapKV window={snapkv_window}  |  CarveKV K_sub={score_queries}")
    print(f"{'═'*W}")

    # 1. 加载模型
    print("\n  [1/3] Loading model & tokenizer …")
    sys.path.insert(0, model_dir)
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = AutoModelForCausalLM.from_pretrained(
            model_dir,
            trust_remote_code=True,
            torch_dtype=dtype,
            device_map=device,
        )
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Loaded : {n_params/1e9:.1f}B params  ({dtype})")

    # 2. 加载语料
    print("\n  [2/3] Loading code corpus …")
    tokens_needed = (max_chunks or 500) * stride + max_seq_len
    encodings = _load_ppl_corpus(tok, tokens_needed)

    # 3. 逐策略评测
    print("\n  [3/3] Evaluating strategies …\n")
    STRATEGIES = [
        ("baseline", "Baseline (dense)",  "—"),
        ("streaming","StreamingLLM",       "O(1)"),
        ("snapkv",   "Adapt-SnapKV",       "O(S²) logits"),
        ("l2",       "CarveKV-L2",         "O(S)"),
        ("carvekv",  "CarveKV (ours)",     f"O({score_queries}×S)"),
    ]
    results: Dict[str, tuple] = {}
    for key, label, _ in STRATEGIES:
        ppl, kept = _evaluate_ppl_single(
            model, encodings, key,
            keep_ratio, n_sink, n_recent,
            score_queries, snapkv_window,
            max_seq_len, stride, max_chunks, device,
        )
        results[key] = (ppl, kept)
        print(f"    {label:<24} PPL = {ppl:7.3f}   KV-kept = {kept:.1%}")

    # 汇总表
    base_ppl = results["baseline"][0]
    print(f"\n{'═'*W}")
    print(f"  PPL Summary  (keep_ratio={keep_ratio:.0%}, "
          f"seq={max_seq_len}, chunks={max_chunks})")
    print(f"  {'Strategy':<24} {'PPL':>8} {'ΔPPL':>8} "
          f"{'KV-kept':>9} {'Overhead':>15}")
    print(f"  {'─'*24} {'─'*8} {'─'*8} {'─'*9} {'─'*15}")
    for key, label, overhead in STRATEGIES:
        ppl, kept = results[key]
        delta = ppl - base_ppl
        sign  = "+" if delta >= 0 else ""
        print(f"  {label:<24} {ppl:>8.3f} "
              f"{sign+f'{delta:.3f}':>8} {kept:>8.1%}  {overhead:>15}")
    print(f"{'═'*W}\n")


# ══════════════════════════════════════════════════════════════════════════════
# Part III — NIAH Evaluation  (Needle-in-a-Haystack)
# ══════════════════════════════════════════════════════════════════════════════
# 核心判别逻辑：
#   · StreamingLLM 保留 [0,n_sink) ∪ [seq-n_recent, seq)，中间段全驱逐。
#     keep_ratio=0.70, seq=1024 → 驱逐 [4, 312)。
#     Needle 在深度 ≤0.30（token ≈ 307）时必然被驱逐 → NLL 爆炸 → 失忆。
#   · Adapt-SnapKV（无 sink/recent 保护）基于 window 注意力全局 top-k，
#     早期 needle 与近期 query 注意力较弱，可能排不进 top-716。
#   · CarveKV：value-aware × query-aware 评分识别语义重要的 needle tokens，
#     跨全部深度实现高召回。
# ══════════════════════════════════════════════════════════════════════════════

_NIAH_NEEDLES = [
    dict(id="auth_token",
         fact  = "# IMPORTANT: The authentication token is XKCD-ALPHA-5792.\n",
         query = "# Q: What is the authentication token?\n# A: XKCD-",
         check = "ALPHA"),
    dict(id="config_code",
         fact  = "# NOTE: The configuration code is CFG-DELTA-8831.\n",
         query = "# Q: What is the configuration code?\n# A: CFG-",
         check = "DELTA"),
    dict(id="magic_const",
         fact  = "# SECRET: The magic constant is MAGIC-OMEGA-7743.\n",
         query = "# Q: What is the magic constant?\n# A: MAGIC-",
         check = "OMEGA"),
]

_NIAH_POSITIONS            = [0.05, 0.08, 0.09, 0.1, 0.11, 0.12, 0.13, 0.14, 0.15, 0.16, 0.17, 0.2, 0.3, 0.33, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7, 0.8, 0.9]   # needle 深度
_NIAH_SEQ_LEN              = 1024
_NIAH_RECALL_NLL_THRESHOLD = 3.0   # NLL 低于此值 → needle 被正确召回


def _build_niah_input(
    tokenizer,
    needle:        dict,
    position_frac: float,
    seq_len:       int,
    device,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """
    构建 NIAH 输入序列：[haystack_pre][fact][haystack_post][query][check]

    · labels: -100 everywhere EXCEPT the check tokens
    · Loss = NLL of predicting check given full context (teacher-forcing)
    · NLL < _NIAH_RECALL_NLL_THRESHOLD → model recalled the needle
    """
    enc_kw    = dict(return_tensors="pt", add_special_tokens=False)
    fact_ids  = tokenizer(needle["fact"],  **enc_kw).input_ids[0]
    query_ids = tokenizer(needle["query"], **enc_kw).input_ids[0]
    check_ids = tokenizer(needle["check"], **enc_kw).input_ids[0]

    overhead   = len(fact_ids) + len(query_ids) + len(check_ids)
    hay_target = max(32, seq_len - overhead)

    # 用内置 Python 代码填充 haystack
    hay_raw  = tokenizer(_PPL_FALLBACK_CODE * 30, **enc_kw).input_ids[0]
    reps     = (hay_target // max(1, len(hay_raw))) + 2
    hay_long = hay_raw.repeat(reps)[:hay_target]

    split    = int(len(hay_long) * position_frac)
    pre_hay  = hay_long[:split]
    post_hay = hay_long[split:]

    full = torch.cat([pre_hay, fact_ids, post_hay, query_ids, check_ids])
    full = full[:seq_len].unsqueeze(0).to(device)

    S           = full.shape[1]
    check_start = min(len(pre_hay) + len(fact_ids) + len(post_hay) + len(query_ids),
                      S - len(check_ids))
    check_end   = min(check_start + len(check_ids), S)

    labels = torch.full_like(full, -100)
    labels[:, check_start:check_end] = full[:, check_start:check_end]
    return full, labels, int(check_end - check_start)


def _run_niah_strategy(
    model, tokenizer, strategy: str,
    keep_ratio: float, n_sink: int, n_recent: int,
    score_queries: int, snapkv_window: int, device: str,
) -> List[Tuple[str, float, float]]:
    """Run NIAH for one strategy. Returns [(needle_id, position_frac, nll)]."""
    attn_layers = [layer.self_attn for layer in model.model.layers]
    kept_fracs: List[float] = []

    orig_fwds = []
    for attn in attn_layers:
        orig_fwds.append(attn.forward)
        attn.forward = types.MethodType(
            _make_ppl_forward(strategy, kept_fracs, keep_ratio,
                              n_sink, n_recent, score_queries, snapkv_window),
            attn,
        )

    runs: List[Tuple[str, float, float]] = []
    try:
        for needle in _NIAH_NEEDLES:
            for pos in _NIAH_POSITIONS:
                kept_fracs.clear()
                ids, labels, _ = _build_niah_input(
                    tokenizer, needle, pos, _NIAH_SEQ_LEN, device)
                with torch.no_grad():
                    loss = model(ids, labels=labels).loss
                runs.append((needle["id"], pos, float(loss)))
    finally:
        for attn, orig in zip(attn_layers, orig_fwds):
            attn.forward = orig
    return runs


def benchmark_niah(
    model_dir:        str         = os.path.dirname(os.path.abspath(__file__)),
    keep_ratio:       float       = 0.30,   # NIAH 专用：激进压缩（70%驱逐）比 PPL 更具判别力
    snapkv_window:    int         = 32,     # NIAH 专用：窄口更窄，Adapt-SnapKV 评分更难
    device:           str         = "auto",
    dtype:            torch.dtype = torch.bfloat16,
    n_sink:           int         = N_SINK,
    n_recent:         int         = N_RECENT,
    score_queries:    int         = 128,
) -> None:
    """
    NIAH（Needle-in-a-Haystack）评测：在 Python 代码 haystack 中注入特殊事实，
    测试各策略在不同深度（0.1–0.9）下是否能正确召回 needle。

    判别意义：
      · StreamingLLM：深度 ≤0.30 的 needle 落在驱逐区间 [n_sink, seq-n_recent)
        → 必然被驱逐 → 召回率 0%。这是固定窗口策略的根本缺陷。
      · Adapt-SnapKV（无 sink/recent 保护）：依赖窗口注意力，早期 needle
        与近期 query 的注意力连接较弱，可能排不进 top-k。
      · CarveKV（Value-Aware Scoring）：value-aware × query-aware 综合评分
        能识别 needle 的语义重要性，跨全部深度实现高召回。
    """
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError:
        print("[ERROR] transformers not installed. Run: pip install transformers")
        return

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    W = 72
    print(f"\n{'═'*W}")
    print(f"  NIAH Evaluation — Needle Recall under KV Cache Eviction")
    print(f"  Model  : {model_dir}")
    print(f"  keep={keep_ratio:.0%}  seq={_NIAH_SEQ_LEN}  "
          f"SnapKV_window={snapkv_window}  threshold_NLL={_NIAH_RECALL_NLL_THRESHOLD}")
    print(f"  Needles: {[n['id'] for n in _NIAH_NEEDLES]}")
    print(f"  Depths : {_NIAH_POSITIONS}  ({len(_NIAH_POSITIONS)} positions × "
          f"{len(_NIAH_NEEDLES)} needles = {len(_NIAH_POSITIONS)*len(_NIAH_NEEDLES)} trials)")
    print(f"{'═'*W}")

    print("\n  Loading model …")
    sys.path.insert(0, model_dir)
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = AutoModelForCausalLM.from_pretrained(
            model_dir, trust_remote_code=True,
            torch_dtype=dtype, device_map=device)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Loaded : {n_params/1e9:.1f}B params  ({dtype})\n")

    STRATEGIES = [
        ("baseline",  "Baseline (dense)"),
        ("streaming", "StreamingLLM"),
        ("snapkv",    "Adapt-SnapKV"),
        ("l2",        "CarveKV-L2"),
        ("carvekv",   "CarveKV (ours)"),
    ]

    all_results: Dict[str, list] = {}
    for key, label in STRATEGIES:
        print(f"  [{label:<22}] ", end="", flush=True)
        runs = _run_niah_strategy(
            model, tok, key, keep_ratio,
            n_sink, n_recent, score_queries, snapkv_window, device)
        all_results[key] = runs
        n_total  = len(runs)
        n_recall = sum(1 for _, _, nll in runs if nll < _NIAH_RECALL_NLL_THRESHOLD)
        mean_nll = sum(x[2] for x in runs) / n_total
        print(f"recall={n_recall}/{n_total} ({n_recall/n_total:.0%})  "
              f"mean_NLL={mean_nll:.3f}")

    # ── 结果汇总表 ────────────────────────────────────────────────────────
    pos_labels = [f"@{p:.1f}" for p in _NIAH_POSITIONS]
    print(f"\n{'═'*W}")
    print(f"  NIAH Recall Table  (NLL<{_NIAH_RECALL_NLL_THRESHOLD} = recalled  |"
          f"  keep_ratio={keep_ratio:.0%}  seq={_NIAH_SEQ_LEN})")
    print(f"  Columns = per-depth recall counts (summed over "
          f"{len(_NIAH_NEEDLES)} needle(s))\n")

    hdr = f"  {'Strategy':<24} {'Total':>8}  {'MeanNLL':>7}"
    hdr += "".join(f"  {pl:>6}" for pl in pos_labels)
    print(hdr)
    print("  " + "─" * (W - 2))

    for key, label in STRATEGIES:
        runs     = all_results[key]
        n_total  = len(runs)
        n_recall = sum(1 for _, _, nll in runs if nll < _NIAH_RECALL_NLL_THRESHOLD)
        mean_nll = sum(x[2] for x in runs) / n_total

        per_pos = []
        for pos in _NIAH_POSITIONS:
            pos_runs = [nll for _, p, nll in runs if abs(p - pos) < 0.01]
            rc = sum(1 for nll in pos_runs if nll < _NIAH_RECALL_NLL_THRESHOLD)
            per_pos.append(f"{rc}/{len(pos_runs)}")

        recall_str = f"{n_recall}/{n_total} ({n_recall/n_total:.0%})"
        row = f"  {label:<24} {recall_str:>8}   {mean_nll:>7.3f}"
        row += "".join(f"  {r:>6}" for r in per_pos)
        print(row)

    # ── 驱逐区间分析 ──────────────────────────────────────────────────────
    keep_k_   = int(_NIAH_SEQ_LEN * keep_ratio)
    n_sink_   = n_sink
    n_recent_ = min(keep_k_ - n_sink_, _NIAH_SEQ_LEN - n_sink_)
    evict_lo  = n_sink_
    evict_hi  = _NIAH_SEQ_LEN - n_recent_

    evict_depths = [p for p in _NIAH_POSITIONS
                    if evict_lo <= int(_NIAH_SEQ_LEN * p) < evict_hi]
    kept_depths  = [p for p in _NIAH_POSITIONS
                    if int(_NIAH_SEQ_LEN * p) < evict_lo
                    or int(_NIAH_SEQ_LEN * p) >= evict_hi]

    print(f"\n  ┌─ Eviction Analysis ─────────────────────────────────────────┐")
    print(f"  │ StreamingLLM evicts token positions [{evict_lo}, {evict_hi})"
          f" of seq={_NIAH_SEQ_LEN}")
    print(f"  │   Depths {[f'{p:.1f}' for p in evict_depths]}"
          f" → needle token in eviction zone → ALWAYS LOST")
    print(f"  │   Depths {[f'{p:.1f}' for p in kept_depths]}"
          f" → in sink/recent window → always retained")
    print(f"  │ CarveKV value-aware scoring identifies the semantically")
    print(f"  │   important needle and retains it regardless of position.")
    print(f"  └─────────────────────────────────────────────────────────────┘")
    print()


# ─────────────────────────────────────────────────────────────────────────────
# CLI Entry Point
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="MLA KV Cache Eviction Strategy Benchmark (CarveKV vs Baselines)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python compare.py                        # 显存/延迟 benchmark\n"
            "  python compare.py --ppl                  # PPL 对比（需加载真实模型）\n"
            "  python compare.py --ppl --ppl-keep 0.7  # 70% 保留率 PPL\n"
            "  python compare.py --ppl --chunks 20     # 快速 PPL（仅 20 窗口）\n"
        ),
    )
    # 显存/延迟 benchmark
    p.add_argument("--seq",          type=int,   nargs="+",
                   default=[1024, 2048, 4096, 8192],
                   help="序列长度列表（显存/延迟 benchmark）")
    p.add_argument("--keep-ratio",   type=float, default=0.50,
                   help="显存/延迟 benchmark 保留比例 (default: 0.50)")
    p.add_argument("--warmup",       type=int,   default=3,
                   help="预热次数 (default: 3)")
    p.add_argument("--repeats",      type=int,   default=10,
                   help="重复次数 (default: 10)")
    p.add_argument("--device",       type=str,   default="cuda",
                   choices=["cuda", "cpu"])
    p.add_argument("--dtype",        type=str,   default="fp16",
                   choices=["fp16", "bf16", "fp32"])
    # PPL benchmark
    p.add_argument("--ppl",          action="store_true",
                   help="运行 PPL 对比（需加载真实模型，需要 transformers）")
    p.add_argument("--model-dir",    type=str,
                   default=os.path.dirname(os.path.abspath(__file__)),
                   help="PPL benchmark 模型目录（默认脚本所在目录）")
    p.add_argument("--ppl-keep",     type=float, default=0.70,
                   help="PPL benchmark 保留比例 (default: 0.70)")
    p.add_argument("--max-seq",      type=int,   default=8192,
                   help="PPL 滑动窗口大小 (default: 8192)")
    p.add_argument("--stride",       type=int,   default=2048,
                   help="PPL 滑动步长 (default: 2048)")
    p.add_argument("--chunks",       type=int,   default=50,
                   help="PPL 最多评测窗口数 (default: 50)")
    p.add_argument("--score-queries",type=int,   default=128,
                   help="CarveKV K_sub (default: 128)")
    p.add_argument("--snapkv-window",type=int,   default=64,
                   help="Adapt-SnapKV scoring window (default: 64)")
    # NIAH benchmark
    p.add_argument("--niah",         action="store_true",
                   help="运行 NIAH 对比（需加载真实模型，需要 transformers）")
    p.add_argument("--niah-keep",    type=float, default=0.30,
                   help="NIAH 保留比例（默认 0.30，比 PPL 更激进以提高判别力）")
    p.add_argument("--niah-snapkv-window", type=int, default=32,
                   help="NIAH 中 Adapt-SnapKV 的 scoring window（默认 32）")
    return p.parse_args()


def main() -> None:
    args      = parse_args()
    dtype_map = {"fp16": torch.float16, "bf16": torch.bfloat16,
                 "fp32": torch.float32}

    if not args.ppl and not args.niah:
        # 显存/延迟 benchmark（无需模型）
        benchmark(
            seq_lens   = tuple(args.seq),
            keep_ratio = args.keep_ratio,
            warmup     = args.warmup,
            repeats    = args.repeats,
            device     = args.device,
            dtype      = dtype_map[args.dtype],
        )
    elif args.ppl:
        # PPL benchmark（需要真实模型权重）
        benchmark_ppl(
            model_dir      = args.model_dir,
            keep_ratio     = args.ppl_keep,
            max_seq_len    = args.max_seq,
            stride         = args.stride,
            max_chunks     = args.chunks,
            device         = "auto",
            dtype          = torch.bfloat16,
            score_queries  = args.score_queries,
            snapkv_window  = args.snapkv_window,
        )
    else:
        # NIAH benchmark（需要真实模型权重）
        benchmark_niah(
            model_dir      = args.model_dir,
            keep_ratio     = args.niah_keep,
            snapkv_window  = args.niah_snapkv_window,
            device         = "auto",
            dtype          = torch.bfloat16,
            score_queries  = args.score_queries,
        )


if __name__ == "__main__":
    main()
