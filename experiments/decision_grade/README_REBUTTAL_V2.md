# Rebuttal v2: two RTX4090s, Python commands

This package adds versioned orchestration. It does not replace modeling_deepseek.py,
common.py, model_adapter.py or the frozen v1 runner. Keep the existing environment,
checkpoint, data ZIP and results. Wait for the current GPU task to finish before
starting another on those same cards. Do not upgrade dependencies mid-comparison.

## Update and preflight

Upload rebuttal_v2_update_20261109.zip to the school project root and run:

```bash
cd /home/chenjinpeng/DeepSeek-Coder-V2-Lite
source .venv/bin/activate
python -m zipfile -e rebuttal_v2_update_20261109.zip .
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
# Example IDs only: retain the two idle physical cards already coordinated.
export CUDA_VISIBLE_DEVICES=0,1
python -m pytest experiments/decision_grade/tests/test_rebuttal_v2.py -q
```

No model weights or LongBench data are included in this update; retain the nine
checkpoint files and LongBench_data.zip. Previous GPU smoke remains valid for
the unchanged core. New scoring conditions still require their real-task pilot.

`launch TASK` only prints the fully expanded Python command. Add `--execute` to
run exactly one task. Each task is resumable unless it is a prepare/analysis task.
This is not a parallel scheduler. Default result root is results/rebuttal_v2.

## A. Nested 48/task cohort and reuse

```bash
python -m experiments.decision_grade.rebuttal_v2.launch cohort48 --execute
python -m experiments.decision_grade.rebuttal_v2.launch subset96 --execute
python -m experiments.decision_grade.rebuttal_v2.launch init-core --execute
python -m experiments.decision_grade.rebuttal_v2.launch import-anchors --execute
```

cohort48 retains all old 24/task inputs and adds six IDs per original stratum.
subset96 contains 12/task for diagnostics. The importer verifies source,
checkpoint index, tokenizer/input/answer equality, budget, placement and generation
protocol. It never forces incompatible sources. v1 files are read-only.
It can import a partially completed anchor run, but the source must not be
writing concurrently. No old scores are silently treated as a new measurement.
If an import is rejected, preserve both directories and inspect the mismatch;
do not delete manifests or edit hashes. Existing archival AutoDL runs without
matching provenance cannot be auto-imported.

## B. Core conditions (4224 total minus reused records)

```bash
python -m experiments.decision_grade.rebuttal_v2.launch core
```

For a first pilot, copy the printed command and append
`--max-samples-per-task 2`. Resume using the normal task afterward:

```bash
python -m experiments.decision_grade.rebuttal_v2.launch core --execute
python -m experiments.decision_grade.rebuttal_v2.launch analyze-core --execute
```

Includes four anchors, five surgical ablations, smoothed SnapKV and prefill H2O.
The same 384 samples and 60% physical budget are shared by all eleven conditions.
The extra extension fingerprint is recorded even for baseline conditions.

## C. Five-budget curve

```bash
python -m experiments.decision_grade.rebuttal_v2.launch curve40 --execute
python -m experiments.decision_grade.rebuttal_v2.launch curve50 --execute
python -m experiments.decision_grade.rebuttal_v2.launch curve70 --execute
python -m experiments.decision_grade.rebuttal_v2.launch curve80 --execute
python -m experiments.decision_grade.rebuttal_v2.launch analyze-curve --execute
python -m experiments.decision_grade.rebuttal_v2.launch init-curve80-routing --execute
python -m experiments.decision_grade.rebuttal_v2.launch import-curve80-routing --execute
python -m experiments.decision_grade.rebuttal_v2.launch curve80-routing --execute
```

The 60% and Full observations come from core48; they are not rerun for the curve.
curve.json reports all fixed points, physical bytes and paired differences.
The optional routing80 diagnostic uses the fixed 96-example subset and includes
its routed reference imported from curve80; do not combine its macro with the 384-example curve.

## D. Extra score mechanisms and sensitivity

```bash
python -m experiments.decision_grade.rebuttal_v2.launch init-mechanisms --execute
python -m experiments.decision_grade.rebuttal_v2.launch import-mechanisms --execute
python -m experiments.decision_grade.rebuttal_v2.launch mechanisms --execute
python -m experiments.decision_grade.rebuttal_v2.launch analyze-mechanisms --execute
python -m experiments.decision_grade.rebuttal_v2.launch init-sensitivity --execute
python -m experiments.decision_grade.rebuttal_v2.launch import-sensitivity --execute
python -m experiments.decision_grade.rebuttal_v2.launch sensitivity --execute
python -m experiments.decision_grade.rebuttal_v2.launch analyze-sensitivity --execute
```

mechanisms uses five conditions × 96, importing its two references from core48: routed, rank_mean reference, raw_mean,
no_value, content_only. Raw/rank mean differ in normalization, not in decision
layer or pooling. content_only removes RoPE only from scoring, not the real
attention operator. No-value disables only the global value modulation.
sensitivity uses nine × 96: routed reference + independent Qg/Qt changes,
two committee alternatives and pool ratios 2/8. D remains 16. A too-short prompt
whose 60% budget is infeasible with pool2 fails instead of changing its budget.

## E. Real long-context quality (352 predictions)

```bash
python -m experiments.decision_grade.rebuttal_v2.launch prepare-natural16 --execute
python -m experiments.decision_grade.rebuttal_v2.launch prepare-code-long --execute
python -m experiments.decision_grade.rebuttal_v2.launch natural16 --execute
python -m experiments.decision_grade.rebuttal_v2.launch code_long --execute
python -m experiments.decision_grade.rebuttal_v2.launch analyze-natural16 --execute
python -m experiments.decision_grade.rebuttal_v2.launch analyze-code_long --execute
```

Natural16: GovReport/QMSum 24 each. Code: the same 20 >=32K RepoBench originals
evaluated at both 16K and 32K. Four methods: Full/routed/smoothedSnap/prefillH2O.
Inputs are actually long enough; no repeated short text. If a previous long
cohort already ran, audit it before running these new cohorts to avoid duplicates.

## F. NIAH (800 predictions)

```bash
python -m experiments.decision_grade.rebuttal_v2.launch niah --execute
```

16K/32K × five depths ×20 targets ×Full/routed/tail-only/smoothedSnap.
Uses new explicit condition names, not a silent redefinition of old baselines.
Outputs raw generations, per-depth and baseline-conditioned recall.

## G. Calibration/test adaptive budget

```bash
python -m experiments.decision_grade.rebuttal_v2.launch prepare-budget --execute
python -m experiments.decision_grade.rebuttal_v2.launch budget --execute
```

Offline raw contexts from GovReport (natural) and RepoBench (code), not WikiText
or CodeSearchNet. This deliberate source choice avoids new offline downloads;
report these domains and do not relabel them as WikiText/CodeSearchNet results.
Per domain:20 calibration +40 test documents, prefix8192/suffix512, no special
tokens. Exact token windows are deduplicated; insufficient data fails explicitly.
Calibration runs prefix-only adaptive to set fixed ratio. Test runs Full,
adaptive and that fixed ratio, scoring ground-truth tokens, never generated text.
Report test mean-budget mismatch; a calibrated ratio is not necessarily exactly
equal-average on the test set. Teacher evaluation uses synchronized single-token
forwards for unambiguous alignment, so runtime may exceed the original batched
teacher estimate. summary.json contains corpus NLL/PPL and actual retention;
raw.jsonl retains per-window/domain records for uncertainty analysis.

## External/optional work is not claimed complete

- xkv_bridge.py validates provenance of an official external export; it does
  not implement or run xKV. Official environment, Base checkpoint support,
  actual factor+RoPE bytes and matching token inputs must still be verified.
- Existing appendix cross-model results are reused; no unverified generic
  MiniCPM loader is supplied or claimed as tested.
- Three-card64K and the optional fixed-token systems replay are not implemented
  in this update. The current code requires exactly two visible GPUs.
- No new full-model quality or timing result has been obtained by writing code.

Inspect status.json/summary.json before calling a grid complete. Store manifest,
raw predictions, frozen samples, environment and both GPUs' memory records.
