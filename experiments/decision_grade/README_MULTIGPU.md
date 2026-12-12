# School server: two RTX 4090 GPUs

This is **contiguous layer model parallelism**, not DDP or tensor parallelism.
One process holds one model: embedding + layers 0–13 on logical cuda:0,
layers 14–26 + final norm + output head on logical cuda:1. Batch remains one.
The model is neither quantized nor offloaded to CPU/disk. All comparisons in a
batch must use the same placement, source snapshot, dtype and protocol.

Reading the local BF16 checkpoint headers gives **14.703 GiB / 14.552 GiB**
of weights with split 14 (29.256 GiB total), excluding buffers, caches and
temporary allocations. This is not the expected runtime peak; use the real
smoke to check each 24GB card's peak and remaining space.

Copy the current root `modeling_deepseek.py`, `configuration_deepseek.py`,
`comprehensive_evaluation.py` and the complete `experiments/` tree to the
school project directory. Keep the original checkpoint/tokenizer files.
The main runner and NIAH now accept `--device-map two_gpu --split-layer 14`.
Older systems/decode runners are not enabled for multi-GPU by these changes.

## 1. Select two available cards and check the environment

The example project path below must be changed if your actual directory differs.
GPU IDs 0,1 are **examples only**. Coordinate two idle cards first: low memory
usage alone is not evidence that a card is idle. Do not stop others' processes.

```bash
cd /home/chenjinpeng/DeepSeek-Coder-V2-Lite
export CUDA_VISIBLE_DEVICES=0,1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python -c "import torch,transformers,accelerate; print('torch',torch.__version__,'CUDA',torch.version.cuda,'transformers',transformers.__version__,'accelerate',accelerate.__version__); print('visible GPUs',torch.cuda.device_count()); print([torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])"
```

If you choose physical cards 5,7, set `CUDA_VISIBLE_DEVICES=5,7`; the Python
commands still use logical cuda:0/cuda:1. Exactly two visible devices are
required. The real-model loader checks at least 20 GiB free on each selected
card before loading. This is a preliminary check, not a memory reservation or
a promise that every context fits. All-GPU visibility is deliberately rejected.
Do not run `torchrun`, spawn two copies, or use DataParallel for this protocol.

## 2. Actual two-GPU correctness check using a tiny random model

No checkpoint weights or dataset download is needed. The same FP32 random
27-layer model runs first on CPU as reference and then split across the two
GPUs, covering all eleven methods. Prefill/decode logits and greedy tokens
must agree (logit tolerance rtol=1e-4, atol=1e-5), budgets and cache ownership
are checked. Repeat with split 18 so the decision layer is on GPU 0 and later
layers are on GPU 1. These are plumbing diagnostics, not scientific results.

```bash
python -m experiments.decision_grade.multigpu_smoke \
  --tiny --contexts 64 --decode-tokens 8 --split-layer 14 \
  --output-dir results/rebuttal_4090/check_tiny_split14

python -m experiments.decision_grade.multigpu_smoke \
  --tiny --contexts 64 --decode-tokens 8 --split-layer 18 \
  --output-dir results/rebuttal_4090/check_tiny_split18
```

Both summary.json files must say `complete: true` and
`cpu_reference_checked: true`. No tiny diagnostic substitutes for a real-model
memory test. Smoke output directories must be empty; smoke has no resume.

## 3. Real BF16 checkpoint: start small, then extend

```bash
python -m experiments.decision_grade.multigpu_smoke \
  --model-path . --contexts 1024 --decode-tokens 8 --split-layer 14 \
  --output-dir results/rebuttal_4090/check_real_1k

python -m experiments.decision_grade.multigpu_smoke \
  --model-path . --contexts 8192 16384 32768 --decode-tokens 8 --split-layer 14 \
  --output-dir results/rebuttal_4090/check_real_long
```

Proceed only after each previous step passes. The diagnostic uses synthetic
repeated token input solely for device/budget/memory checks. It checks all cache
tracks stay on the owning layer's GPU, exact post-prefill cache lengths, and
growth by decode_tokens-1 entries. It does not establish NIAH or task quality.
Actual input-dependent MoE workloads may have different peaks, so run the real
task pilot below before the entire batch. If 32K fails, preserve the failure
and use a new output directory to test an alternative split. Do not silently
shorten official inputs or switch precision. GPU OOM is not a completed result.

Outputs include environment.json, placement.json, results.json, summary.json,
and failures.jsonl on error. `cuda_memory` contains **per-process PyTorch**
allocated/reserved and peak values for both GPUs, plus global free/total bytes.
For whole-card usage also inspect nvidia-smi/nvtop. Report a multi-GPU result as
multi-GPU; never merge these timings into the old single-GPU systems table.

## 4. Freeze 8K samples (CPU selection, no model weights)

For an offline school server, upload `LongBench_data.zip` using the instructions
in `README_OFFLINE.md`. All prepare commands below read that explicit local ZIP.

```bash
python -m experiments.decision_grade.rebuttal_longbench prepare \
  --model-path . --output-dir results/rebuttal_4090/inputs8k \
  --contexts 8192 --samples-per-task 24 \
  --source-samples experiments/decision_grade/configs/rebuttal_source_samples.json \
  --longbench-archive LongBench_data.zip
```

## 5. Real task pilot, then finish current-source anchors

```bash
python -m experiments.decision_grade.rebuttal_longbench run \
  --model-path . --device cuda:0 --device-map two_gpu --split-layer 14 \
  --samples-json results/rebuttal_4090/inputs8k/samples.json \
  --output-dir results/rebuttal_4090/anchors8k \
  --methods full_cache effective_support_routed routed_tail_only snapkv_mla_adapted \
  --max-samples-per-task 2

python -m experiments.decision_grade.rebuttal_longbench run \
  --model-path . --device cuda:0 --device-map two_gpu --split-layer 14 \
  --samples-json results/rebuttal_4090/inputs8k/samples.json \
  --output-dir results/rebuttal_4090/anchors8k \
  --methods full_cache effective_support_routed routed_tail_only snapkv_mla_adapted
```

The second command skips the completed pilot keys. `runtime_seconds` synchronizes
both GPUs. Each prediction records both devices' CUDA peaks; runtime.json gives
an initial ETA. Replace the old single-GPU time estimate with this pilot.

## 6. Ablations, baselines, paired analysis

```bash
python -m experiments.decision_grade.rebuttal_longbench run \
  --model-path . --device cuda:0 --device-map two_gpu --split-layer 14 \
  --samples-json results/rebuttal_4090/inputs8k/samples.json \
  --output-dir results/rebuttal_4090/ablations8k \
  --methods routed_global_only routed_fixed_quota routed_rank_mean routed_single_l16 routed_no_pooling

python -m experiments.decision_grade.rebuttal_longbench run \
  --model-path . --device cuda:0 --device-map two_gpu --split-layer 14 \
  --samples-json results/rebuttal_4090/inputs8k/samples.json \
  --output-dir results/rebuttal_4090/baselines8k \
  --methods snapkv_mla_smoothed h2o_mla_adapted

python -m experiments.decision_grade.rebuttal_longbench analyze \
  --samples-json results/rebuttal_4090/inputs8k/samples.json \
  --run-dirs results/rebuttal_4090/anchors8k results/rebuttal_4090/ablations8k results/rebuttal_4090/baselines8k \
  --output-dir results/rebuttal_4090/analysis8k
```

## 7. Real long-context quality

```bash
python -m experiments.decision_grade.rebuttal_longbench prepare \
  --model-path . --output-dir results/rebuttal_4090/inputs16k \
  --tasks gov_report repobench-p --contexts 16384 --min-input-tokens 16384 --samples-per-task 24 \
  --longbench-archive LongBench_data.zip

python -m experiments.decision_grade.rebuttal_longbench run \
  --model-path . --device cuda:0 --device-map two_gpu --split-layer 14 \
  --samples-json results/rebuttal_4090/inputs16k/samples.json \
  --output-dir results/rebuttal_4090/quality16k \
  --methods full_cache effective_support_routed snapkv_mla_smoothed

python -m experiments.decision_grade.rebuttal_longbench analyze \
  --samples-json results/rebuttal_4090/inputs16k/samples.json \
  --run-dirs results/rebuttal_4090/quality16k --output-dir results/rebuttal_4090/analysis16k

python -m experiments.decision_grade.rebuttal_longbench prepare \
  --model-path . --output-dir results/rebuttal_4090/inputs32k \
  --tasks repobench-p --contexts 32768 --min-input-tokens 32768 --samples-per-task 20 \
  --longbench-archive LongBench_data.zip

python -m experiments.decision_grade.rebuttal_longbench run \
  --model-path . --device cuda:0 --device-map two_gpu --split-layer 14 \
  --samples-json results/rebuttal_4090/inputs32k/samples.json \
  --output-dir results/rebuttal_4090/quality32k \
  --methods full_cache effective_support_routed snapkv_mla_smoothed

python -m experiments.decision_grade.rebuttal_longbench analyze \
  --samples-json results/rebuttal_4090/inputs32k/samples.json \
  --run-dirs results/rebuttal_4090/quality32k --output-dir results/rebuttal_4090/analysis32k
```

## 8. NIAH

```bash
python -m experiments.decision_grade.long_context_niah \
  --model-path . --device cuda:0 --device-map two_gpu --split-layer 14 \
  --output-dir results/rebuttal_4090/niah16k32k \
  --contexts 16384 32768 --trials-per-depth 10 \
  --conditions full_cache carvekv_fixed_60 snapkv_mla_adapted_fixed_60
```

NIAH also uses lazy masks and last-position logits, records both GPUs' peaks,
and reports per-depth and baseline-conditioned recall. Keep all raw records.

## Validation boundary

Local validation can exercise real CPU+CUDA sharding with small identical
weights, including committee reduction, retroactive pruning, later-layer
pruning, pooling, cache contents and prefill/decode logits. The local machine
has only one 8GB GPU. This does **not** assert that the school's two 4090s or
the 16B checkpoint have already passed. Complete steps 2–3 on the school server.

All formal tasks are serial on the same two cards. Use fresh result directories:
source hashes and placement are part of resume/merge identity. Do not mix old
single-GPU observations with these runs. If you change split-layer, use a new
directory and apply the same split to every compared method.
