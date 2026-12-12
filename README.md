# CarveKV

CarveKV is a training-free KV-cache eviction framework for Multi-Head Latent
Attention (MLA). This repository contains the current instrumented
DeepSeek-Coder-V2-Lite implementation, matched-physical-budget comparisons,
component ablations, long-context and NIAH evaluations, and subsequent
budget-calibration experiments.

The primary paper policy is `effective_support_routed`. Controlled variants
include `routed_no_pooling` and `v2_committee3`. Reports preserve each variant's
method name and evaluation protocol. Post-prefill cache size and peak prefill
GPU allocation are distinct measurements.

## Installation

Use Python 3.12. Install a PyTorch build compatible with your GPU and driver
using the [official installation instructions](https://pytorch.org/get-started/locally/).
The recorded dual-4090 experiments used BF16 and Transformers 4.57.1.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Checkpoint and datasets

The experiment engine explicitly imports `modeling_deepseek.py` from the local
checkpoint directory. Download the checkpoint into a separate directory, then
copy its weight shards into the repository root so the instrumented Python
sources and supplied configuration remain in use.

```bash
hf download deepseek-ai/DeepSeek-Coder-V2-Lite-Base --local-dir ../DeepSeek-Coder-V2-Lite-Base
python -c "from pathlib import Path; import shutil; [shutil.copy2(p, Path(p.name)) for p in Path('../DeepSeek-Coder-V2-Lite-Base').glob('*.safetensors')]"
```

The original model/tokenizer configuration is included. Use the supplied
experiment entry points to select the instrumented implementation. Follow the
upstream [model license](third_party_licenses/LICENSE-MODEL).

The frozen LongBench source manifest contains sample IDs and strata.
Benchmark content is obtained separately. For the offline workflow, place the
official LongBench `data.zip` in the repository root as `LongBench_data.zip`.
See [offline setup](experiments/decision_grade/README_OFFLINE.md).

## Two RTX 4090 GPUs

The supported placement uses one process and contiguous layer model parallelism.
With `--split-layer 14`, embedding and layers 0–13 occupy logical GPU 0,
and layers 14–26 plus the output head occupy logical GPU 1. The loader checks
that each selected GPU has at least 20 GiB free before loading.

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0,1

# Tiny random model: placement and cache correctness without checkpoint weights.
python -m experiments.decision_grade.multigpu_smoke \
  --tiny --contexts 64 --decode-tokens 8 --split-layer 14 \
  --output-dir results/smoke_tiny

# Real checkpoint: start with a short prompt.
python -m experiments.decision_grade.multigpu_smoke \
  --model-path . --contexts 1024 --decode-tokens 8 --split-layer 14 \
  --output-dir results/smoke_real_1k
```

Replace GPU IDs with two available cards. See the complete
[multi-GPU instructions](experiments/decision_grade/README_MULTIGPU.md)
before extending context lengths.

## Fresh matched-budget LongBench run

Run commands from the repository root. Preparation freezes inputs once.
Generation resumes from completed JSONL records when rerun with the same protocol.

```bash
python -m experiments.decision_grade.rebuttal_v2.run_quality prepare \
  --model-path . --output-dir results/example/inputs \
  --contexts 8192 --samples-per-task 20 \
  --source-samples experiments/decision_grade/configs/rebuttal_source_samples.json \
  --longbench-archive LongBench_data.zip

python -m experiments.decision_grade.rebuttal_v2.run_quality run \
  --model-path . --device cuda:0 --device-map two_gpu --split-layer 14 \
  --samples-json results/example/inputs/samples.json \
  --output-dir results/example/run40 --retained-ratio 0.40 \
  --methods effective_support_routed routed_no_pooling snapkv_mla_smoothed

python -m experiments.decision_grade.rebuttal_v2.run_quality analyze \
  --samples-json results/example/inputs/samples.json \
  --run-dirs results/example/run40 --output-dir results/example/analysis40
```

Use a new output directory for each retention ratio. Frozen samples can be
shared across budgets. Each comparison checks actual post-prefill latent/RoPE
cache bytes. Baseline names ending in `_mla_adapted` and `snapkv_mla_smoothed`
identify the in-house MLA adaptations used by these experiments.

## Experiment entry points

| Code or guide | Purpose |
| --- | --- |
| [modeling_deepseek.py](modeling_deepseek.py) | Current CarveKV implementation and later decode-stage extensions |
| [paper table runner](experiments/paper_tables_routed.py) | Original PPL, NIAH and system measurements |
| [decision-grade experiments](experiments/decision_grade/README.md) | Protocols, budget matching and paired analysis |
| [rebuttal experiments](experiments/decision_grade/README_REBUTTAL.md) | Frozen-sample ablations and quality evaluation |
| [v2 orchestration](experiments/decision_grade/README_REBUTTAL_V2.md) | Core evaluation, mechanisms, sensitivity, curves and long contexts |
| [decode eviction](experiments/decode_eviction/README.md) | Subsequent decode-stage experiments |
| [no-pooling confirmation](experiments/decision_grade/README_NO_POOLING_CONFIRM.md) | Three-method 40% confirmation |
| [five-budget curve](experiments/decision_grade/README_NO_POOLING_CURVE.md) | Locked configurations at 40–80% retention |
| [local-context variants](experiments/decision_grade/README_BUDGET_LOCAL_CONTEXT.md) | Tail-score smoothing and recent-token protection |
| [follow-up ablations](experiments/decision_grade/README_BUDGET_FOLLOWUP.md) | Tail quota cap and paired committee comparison |

Historical root-level evaluation scripts are retained. Prefer the
`experiments/decision_grade/` entry points for matched-budget comparisons.
Follow-up orchestration commands expect the earlier frozen inputs and manifests
described in their guides. The fresh-run example above supports a new checkout
without historical result folders.

## Tests

```bash
python -m pytest -q experiments/decision_grade/tests experiments/tail_aware_carvekv/tests experiments/decode_eviction/tests
```

Most tests use synthetic inputs or tiny random models. Two-GPU checks require
the corresponding hardware. New model-scale timings and quality scores require
the checkpoint, datasets and an appropriate GPU environment.

## Upstream notices

DeepSeek code and model terms are retained in
[third_party_licenses](third_party_licenses/).
