# Rebuttal experiments (2026-11-09)

For the school's **two RTX 4090s**, use `README_MULTIGPU.md` instead. The Python
commands there add `--device-map two_gpu`, include staged hardware validation,
and use separate result directories. Commands below default to a large-memory
single GPU; merely exposing two GPUs does not enable model splitting.

Run from `/root/autodl-tmp` on one GPU. Upload the current root
`modeling_deepseek.py`, `configuration_deepseek.py`, `comprehensive_evaluation.py`
and the **complete `experiments/` directory**. Do not upload the old supplement
in place of the root code. Reuse the existing model/tokenizer weights.

The new runner is `python -m experiments.decision_grade.rebuttal_longbench`.
It explicitly loads the instrumented DeepSeek implementation. This protocol is
for DeepSeek-Coder-V2-Lite-Base, not a generic MiniCPM/TransMLA loader.

## Protocol and methods

All new routed ablations keep decision layer 16, sink 4, recent 16, complete
content+RoPE scoring, prompt-wide stratified queries and 60% physical bytes.

| Name | Only intended change from effective_support_routed |
|---|---|
| routed_global_only | tail quota = 0 |
| routed_tail_only | tail quota = K; clean common-pipeline tail anchor |
| routed_fixed_quota | tail quota = floor(0.5 K + 0.5); pool weights follow quota |
| routed_rank_mean | mean percentile ranks instead of half mean + half top-two |
| routed_single_l16 | global evidence from L16 only; decision still at L16 |
| routed_no_pooling | no super tokens; original keep count re-solved at same bytes |
| snapkv_mla_smoothed | in-house MLA SnapKV scorer plus prefix avg-pool kernel 5 |

The smoothed baseline uses a **predeclared** kernel, not a test-set search. Like
the existing SnapKV-style baseline it averages heads, uses a shared mask and
protects a 10%-of-prompt recent region. It is not official SnapKV. The new H2O
quality condition uses the existing **prefill-only** prompt-wide sampled scorer,
not official online H2O. Baseline protection differs from CarveKV and is recorded.

Actual latent/RoPE prompt-cache bytes are captured after prefill and before decode
appends. These exclude metadata, weights and temporary activations, and are not
peak GPU allocation. Generation uses the existing greedy task limits. A lazy
causal mask and last-position vocabulary projection apply equally to all methods.
These timings are synchronized generation wall time, not the old GPU-event table.

## Commands

All commands below also have task aliases in `run_rebuttal.sh`, for example
`bash experiments/decision_grade/run_rebuttal.sh prepare8k` and then `pilot`.
Supported tasks: prepare8k, pilot, anchors, ablations, baselines, analyze8k,
prepare16k, quality16k, analyze16k, prepare32k, quality32k, analyze32k, niah.
Use them sequentially, not concurrently on the same GPU. `MODEL_PATH` defaults
to `/root/autodl-tmp`; `OUTPUT_ROOT` defaults to `results/rebuttal`.

```bash
cd /root/autodl-tmp
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

Dependencies are those of the existing experiment environment; do not upgrade
torch/transformers just for this runner. LongBench uses the official cached
`THUDM/LongBench/data.zip`. Enable offline flags only if its cache is complete.

### 1. Freeze the 8K sample subset (CPU, no model weights)

The bundled source manifest contains only IDs and strata from the completed
800-example quality runs. This chooses six IDs per original stratum, 24/task.
No old prediction scores are imported. The generated samples.json stores the
actual tokenizer inputs, answers, generation limits and their checksum.

```bash
python -m experiments.decision_grade.rebuttal_longbench prepare \
  --model-path /root/autodl-tmp --output-dir results/rebuttal/inputs8k \
  --contexts 8192 --samples-per-task 24 \
  --source-samples experiments/decision_grade/configs/rebuttal_source_samples.json
```

### 2. Balanced pilot / reference anchors

```bash
python -m experiments.decision_grade.rebuttal_longbench run \
  --model-path /root/autodl-tmp \
  --samples-json results/rebuttal/inputs8k/samples.json \
  --output-dir results/rebuttal/anchors8k \
  --methods full_cache effective_support_routed routed_tail_only snapkv_mla_adapted \
  --max-samples-per-task 2
```

This is a resumable partial run, not a formal quality result. It tests all eight
tasks and records per-example seconds in predictions.jsonl and ETA in runtime.json.
Complete these same anchors without repeating the pilot records:

```bash
python -m experiments.decision_grade.rebuttal_longbench run \
  --model-path /root/autodl-tmp \
  --samples-json results/rebuttal/inputs8k/samples.json \
  --output-dir results/rebuttal/anchors8k \
  --methods full_cache effective_support_routed routed_tail_only snapkv_mla_adapted
```

This recomputes only the selected subset to establish references under the same
current source and inference path. The older archived predictions have no
matching source checksum, so the runner deliberately does not silently reuse
them as interchangeable observations. The original 800-example main experiment
remains intact and is not rerun.

### 3. Five ablations (960 new predictions)

```bash
python -m experiments.decision_grade.rebuttal_longbench run \
  --model-path /root/autodl-tmp \
  --samples-json results/rebuttal/inputs8k/samples.json \
  --output-dir results/rebuttal/ablations8k \
  --methods routed_global_only routed_fixed_quota routed_rank_mean routed_single_l16 routed_no_pooling
```

To schedule ablations individually, use one method and a separate output
directory, e.g. `--methods routed_global_only --output-dir results/rebuttal/global8k`.
Analyze only disjoint groups; do not pass both a combined run and its individual
copies. Never change a directory's methods or source halfway through a run.

### 4. Two additional quality baselines (384 predictions)

```bash
python -m experiments.decision_grade.rebuttal_longbench run \
  --model-path /root/autodl-tmp \
  --samples-json results/rebuttal/inputs8k/samples.json \
  --output-dir results/rebuttal/baselines8k \
  --methods snapkv_mla_smoothed h2o_mla_adapted
```

### 5. Merge and paired analysis (CPU)

```bash
python -m experiments.decision_grade.rebuttal_longbench analyze \
  --samples-json results/rebuttal/inputs8k/samples.json \
  --run-dirs results/rebuttal/anchors8k results/rebuttal/ablations8k results/rebuttal/baselines8k \
  --output-dir results/rebuttal/analysis8k
```

Outputs: scores.csv, summary.json, paired_deltas.json and timing.json. The
bootstrap resamples paired examples **within each fixed task** (2000 resamples),
then averages tasks equally. It does not establish generalization to arbitrary
tasks. Positive delta means the listed method exceeds routed CarveKV. Partial
grids have no macro or paired CI and analyze exits with code 2.

### 6. Freeze truly long 16K inputs (CPU)

```bash
python -m experiments.decision_grade.rebuttal_longbench prepare \
  --model-path /root/autodl-tmp --output-dir results/rebuttal/inputs16k \
  --tasks gov_report repobench-p --contexts 16384 \
  --min-input-tokens 16384 --samples-per-task 24
```

Eligibility uses actual tokenized prompts, not the dataset length field. The
same 48 originals are middle-truncated to 16K for every method. Sampling
is stratified within the eligible pool. Preparation fails if there are too few
long originals; do not fill them by repetition or silently substitute tasks.

### 7. Long-context quality (144 + 60 predictions)

An actual CPU tokenization audit of the cached official data found only **3**
GovReport and **20** RepoBench-P prompts with at least 32768 tokens (28 and 157
at 16384). Therefore the originally proposed 24/task at 32K is not runnable.
Use both tasks at 16K, and a separately labeled 20-example code subset at 32K.
These are different cohorts, not a paired length-scaling curve. Do not claim
32K summarization evidence from this design.

```bash
python -m experiments.decision_grade.rebuttal_longbench run \
  --model-path /root/autodl-tmp \
  --samples-json results/rebuttal/inputs16k/samples.json \
  --output-dir results/rebuttal/quality16k \
  --methods full_cache effective_support_routed snapkv_mla_smoothed

python -m experiments.decision_grade.rebuttal_longbench analyze \
  --samples-json results/rebuttal/inputs16k/samples.json \
  --run-dirs results/rebuttal/quality16k --output-dir results/rebuttal/analysis16k

python -m experiments.decision_grade.rebuttal_longbench prepare \
  --model-path /root/autodl-tmp --output-dir results/rebuttal/inputs32k \
  --tasks repobench-p --contexts 32768 \
  --min-input-tokens 32768 --samples-per-task 20

python -m experiments.decision_grade.rebuttal_longbench run \
  --model-path /root/autodl-tmp \
  --samples-json results/rebuttal/inputs32k/samples.json \
  --output-dir results/rebuttal/quality32k \
  --methods full_cache effective_support_routed snapkv_mla_smoothed

python -m experiments.decision_grade.rebuttal_longbench analyze \
  --samples-json results/rebuttal/inputs32k/samples.json \
  --run-dirs results/rebuttal/quality32k --output-dir results/rebuttal/analysis32k
```

### 8. Long-context NIAH (300 predictions)

```bash
python -m experiments.decision_grade.long_context_niah \
  --model-path /root/autodl-tmp --output-dir results/rebuttal/niah16k32k \
  --contexts 16384 32768 --trials-per-depth 10 \
  --conditions full_cache carvekv_fixed_60 snapkv_mla_adapted_fixed_60
```

This retains the established NIAH baseline definition (unsmoothed SnapKV-style),
five depths, six confusable decoys and short greedy extraction. It is a separate
diagnostic from the long real tasks. Summary includes per-depth and
baseline-conditioned recall. For 20 trials/depth, use a **new** directory and
`--trials-per-depth 20`; do not append a different protocol to the 10-trial run.

## Runtime / restart / scope

Historical estimates, not measurements on the RTX PRO 6000: five ablations
3–6h, two baselines 1.5–3h, long quality 2–5h, NIAH 2–4h. Establishing the four
current-source anchors adds roughly 2–4h including the pilot. Plan 12–24 GPU
hours in total (conservative allowance), then replace estimates with pilot wall times. Data downloading,
preparation, environment setup and code changes are separate costs.

Rerun the identical command to resume; completed keys are skipped. Keep the
same files and environment while running a batch. A source/protocol mismatch
requires a new output directory. The runner refuses cross-source merges and
does not fabricate completed macro results after an OOM/failure. Failures append
to failures.jsonl and stop; resolve the cause before restarting.

No real-checkpoint or server benchmark is performed by writing this code. Local
tests use random tiny models. xKV reproduction, generic cross-model porting and
online decode experiments remain separate tasks, not purported implementations
in this runner.
