# Decision-grade CarveKV experiments

This suite runs four reviewer-facing experiments:
large-sample cross-layer persistence, matched-physical-budget LongBench quality,
canonical matched-budget suffix perplexity, and repeated single-GPU system
measurements. Raw JSONL records are flushed after every sample and completed
records are skipped when a command is restarted.

## AutoDL setup

Run from the repository root. The checkpoint and `modeling_deepseek.py` must be
in that directory.

```bash
export HF_ENDPOINT=https://hf-mirror.com
export CARVEKV_HF_HOME=/root/autodl-tmp/huggingface
export HF_HOME="$CARVEKV_HF_HOME"
export CUDA_VISIBLE_DEVICES=0

python -m pip install -U "transformers==4.57.1" accelerate datasets scipy numpy pytest rouge fuzzywuzzy python-Levenshtein
python -m pytest experiments/decision_grade/tests -q
```

The manifest records the CUDA-reported device string. On your server it should
read `vGPU-48GB`. Keep the manifest with the results; do not replace this with a
guessed physical-card model.

## Claim-validation and expanded-quality runs

These commands use the current AutoDL layout, where both the checkpoint and
repository files are directly under `/root/autodl-tmp`. Always use new output
directories; the completed routed LongBench confirmation and Table 3 NIAH
directories are not inputs to these runs.

The causal-control run retains the frozen 80-window protocol but observes the
final RoPE-complete, prompt-wide stratified score path. It writes raw and
eligibility-normalized correlations/Jaccards, within-position-bin controls, and
the analytic uniform-causal profile.

```bash
cd /root/autodl-tmp
CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python -m experiments.decision_grade.cross_layer_persistence \
  --model-path /root/autodl-tmp \
  --output-dir /root/autodl-tmp/results/cross_layer_causal_control
```

The adaptive-budget run evaluates full cache and adaptive routed CarveKV first,
then solves one equal-average fixed physical-retention control on the same
deterministic suffix-PPL windows.

```bash
CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python -m experiments.decision_grade.adaptive_budget_validation \
  --model-path /root/autodl-tmp \
  --output-dir /root/autodl-tmp/results/adaptive_budget_validation
```

The expanded four-task LongBench run below uses 100 stratified examples per
task. Replace `--samples-per-task 100` with `--all-samples` for complete task
splits. `snapkv_mla_adapted` remains an explicitly in-house MLA adaptation.

```bash
CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python -m experiments.tail_aware_carvekv.smoke_longbench \
  --model-path /root/autodl-tmp \
  --output-dir /root/autodl-tmp/results/longbench_expanded_100 \
  --samples-per-task 100 \
  --max-context-tokens 8192 \
  --methods full_cache effective_support_routed tail_hybrid_100 snapkv_mla_adapted \
  --max-runtime-minutes 0
```

Long-context NIAH is independent of Table 3. The default is five context
lengths from 4K through 64K, five depths, and 20 targets per depth.

```bash
CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python -m experiments.decision_grade.long_context_niah \
  --model-path /root/autodl-tmp \
  --output-dir /root/autodl-tmp/results/niah_long_context
```

Generate the baseline compatibility table separately. xKV is marked as an
external official reproduction requiring actual-byte matching; LCA is not
assigned a numerical result without official executable code.

```bash
python -m experiments.decision_grade.baseline_compatibility \
  --output-dir /root/autodl-tmp/results/baseline_compatibility
```

## Smoke tests

```bash
python -m experiments.decision_grade.cross_layer_persistence \
  --model-path . --output-dir results/smoke/cross_layer --smoke-test

python -m experiments.decision_grade.longbench_matched_budget \
  --model-path . --output-dir results/smoke/longbench --smoke-test

python -m experiments.decision_grade.suffix_ppl_matched_budget \
  --model-path . --output-dir results/smoke/suffix_ppl --smoke-test

python -m experiments.decision_grade.system_benchmark \
  --model-path . --output-dir results/smoke/system --smoke-test
```

Smoke outputs only verify execution and must not be used as paper results.

## Runtime calibration

Calibration estimates the current vGPU allocation before committing to the paper
run. It uses eight cross-layer windows, two stratified examples per LongBench task
with full cache and CarveKV, and a small five-method system grid.

```bash
python -m experiments.decision_grade.cross_layer_persistence \
  --model-path . --output-dir results/calibration/cross_layer --calibration

python -m experiments.decision_grade.longbench_matched_budget \
  --model-path . --output-dir results/calibration/longbench --calibration

python -m experiments.decision_grade.system_benchmark \
  --model-path . --output-dir results/calibration/system --calibration
```

Inspect each `runtime.json` before starting the paper run. `vGPU-48GB` identifies
the memory allocation, not the underlying GPU or compute quota, so six to eight
hours is a target rather than a guarantee.

## Confirmatory review protocol (recommended)

Run these jobs sequentially on one 48 GB vGPU. The LongBench grid contains six
tasks chosen to cover QA, summarization, and code completion: Qasper, HotpotQA,
GovReport, QMSum, LCC, and RepoBench-P. It uses 64 length-stratified examples per
task and six methods, for exactly 2,304 predictions. The physical target is 60%
of the prompt cache for every compressed method, including any CarveKV super
tokens.

```bash
python -m experiments.decision_grade.longbench_matched_budget \
  --review-scale \
  --model-path /root/autodl-tmp/DeepSeek-Coder-V2-Lite \
  --output-dir /root/autodl-tmp/results/longbench_confirmatory \
  --retained-ratio 0.60
```

The canonical perplexity run uses 100 deterministic windows from the
CodeSearchNet/Python test split. Each window has a 4,096-token prefix and a
512-token scored suffix, with a 512-token stride. It applies the same six methods
and therefore produces exactly 600 method-window records. The runner uses true
absolute suffix positions even though compressed caches are physically shorter,
scores all 512 suffix tokens (including the first token after the prefix), and
reports corpus-level token-weighted perplexity plus paired per-window bootstrap
intervals against CarveKV.

```bash
python -m experiments.decision_grade.suffix_ppl_matched_budget \
  --review-scale \
  --model-path /root/autodl-tmp/DeepSeek-Coder-V2-Lite \
  --output-dir /root/autodl-tmp/results/suffix_ppl_confirmatory
```

The measured 1,024-prediction LongBench run in this repository took about 2.03
hours, which projects the 2,304-prediction confirmatory grid to roughly 4.5--5.5
hours on a comparable allocation. Reserve another 1.5--4 hours for suffix PPL;
the exact rate depends on the underlying GPU hidden behind the vGPU allocation.
Together the two jobs are designed for a roughly 6--12 hour window.

Recommended order:

1. Run the complete pytest command from the setup section.
2. Run both LongBench and suffix-PPL smoke commands.
3. Run confirmatory LongBench.
4. Run confirmatory suffix PPL.
5. Run the system benchmark only if time remains.

Every command resumes by default. Re-run the identical command after an
interruption; completed JSONL keys are skipped. Do not change a protocol flag in
an existing output directory. Each confirmatory directory should contain
`manifest.json`, `runtime.json`, raw predictions or `raw.jsonl`, and a JSON/CSV/
LaTeX summary. Preserve `failures.jsonl` if a failed attempt occurred; the final
summary separately records unresolved and historical failures.

## Earlier time-bounded exploratory protocol (default)

Cross-layer persistence uses 40 natural-language and 40 Python-code windows,
the same 512 sampled query positions at every observed layer, and sample-level
bootstrap confidence intervals. All 45 layer pairs are retained, giving exactly
3,600 raw pair records.

```bash
python -m experiments.decision_grade.cross_layer_persistence \
  --model-path . --output-dir results/paper/cross_layer
```

LongBench retains all eight tasks and all eight methods. It selects 16 examples
per task with deterministic equal sampling from four rank-based length strata,
giving exactly 1,024 predictions. Every compressed method is rejected if any layer
misses the 60% physical cache target; CarveKV's target includes its super tokens.

```bash
python -m experiments.decision_grade.longbench_matched_budget \
  --model-path . --output-dir results/paper/longbench \
  --retained-ratio 0.60 --max-context 8192
```

The system benchmark requires exactly one visible GPU, performs five warm-ups
and 30 single-run repetitions per condition. The default paper grid uses 4K and
16K contexts with full cache, CarveKV, hard eviction, MLA-adapted SnapKV, and
StreamingLLM. Both 128/512-token checkpoints are retained, giving 600 raw records.

```bash
python -m experiments.decision_grade.system_benchmark \
  --model-path . --output-dir results/paper/system \
  --retained-ratio 0.60
```

When retaining these earlier results in the appendix, describe the quality result
exactly as “Stratified LongBench eight-task subset (16 examples per task)”; do not
call it full LongBench or merge its absolute scores with the confirmatory grid.

## Original full-scale protocol

The previous comprehensive settings remain available with `--full-scale`. Use a
separate output directory. Cross-layer restores 300 windows per domain, LongBench
uses complete task splits, and system timing restores the 4K/8K/16K/32K grid and
seven methods.

```bash
python -m experiments.decision_grade.cross_layer_persistence \
  --model-path . --output-dir results/full/cross_layer --full-scale

python -m experiments.decision_grade.longbench_matched_budget \
  --model-path . --output-dir results/full/longbench --full-scale

python -m experiments.decision_grade.system_benchmark \
  --model-path . --output-dir results/full/system --full-scale
```

All commands resume by default. Use a new output directory if you change any
protocol argument. Compact cross-layer/system summaries can be regenerated with:

```bash
python -m experiments.decision_grade.summarize results/paper/cross_layer
python -m experiments.decision_grade.summarize results/paper/system
```

Return each run's `manifest.json`, `summary.json` or `scores.json`, raw JSONL, and
`failures.jsonl` (if present) for paper-table generation and consistency checks.
