#!/usr/bin/env bash
# One GPU, one task at a time. See README_REBUTTAL.md for protocol definitions.
set -euo pipefail
MODEL_PATH="${MODEL_PATH:-/root/autodl-tmp}"
OUTPUT_ROOT="${OUTPUT_ROOT:-results/rebuttal}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
cd "$MODEL_PATH"

entry=(python -m experiments.decision_grade.rebuttal_longbench)
run8k() {
  "${entry[@]}" run --model-path "$MODEL_PATH" \
    --samples-json "$OUTPUT_ROOT/inputs8k/samples.json" "$@"
}
case "${1:-help}" in
  prepare8k)
    "${entry[@]}" prepare --model-path "$MODEL_PATH" --output-dir "$OUTPUT_ROOT/inputs8k" \
      --contexts 8192 --samples-per-task 24 \
      --source-samples experiments/decision_grade/configs/rebuttal_source_samples.json ;;
  pilot)
    run8k --output-dir "$OUTPUT_ROOT/anchors8k" \
      --methods full_cache effective_support_routed routed_tail_only snapkv_mla_adapted \
      --max-samples-per-task 2 ;;
  anchors)
    run8k --output-dir "$OUTPUT_ROOT/anchors8k" \
      --methods full_cache effective_support_routed routed_tail_only snapkv_mla_adapted ;;
  ablations)
    run8k --output-dir "$OUTPUT_ROOT/ablations8k" \
      --methods routed_global_only routed_fixed_quota routed_rank_mean routed_single_l16 routed_no_pooling ;;
  baselines)
    run8k --output-dir "$OUTPUT_ROOT/baselines8k" \
      --methods snapkv_mla_smoothed h2o_mla_adapted ;;
  analyze8k)
    "${entry[@]}" analyze --samples-json "$OUTPUT_ROOT/inputs8k/samples.json" \
      --run-dirs "$OUTPUT_ROOT/anchors8k" "$OUTPUT_ROOT/ablations8k" "$OUTPUT_ROOT/baselines8k" \
      --output-dir "$OUTPUT_ROOT/analysis8k" ;;
  prepare16k)
    "${entry[@]}" prepare --model-path "$MODEL_PATH" --output-dir "$OUTPUT_ROOT/inputs16k" \
      --tasks gov_report repobench-p --contexts 16384 --min-input-tokens 16384 --samples-per-task 24 ;;
  quality16k)
    "${entry[@]}" run --model-path "$MODEL_PATH" --samples-json "$OUTPUT_ROOT/inputs16k/samples.json" \
      --output-dir "$OUTPUT_ROOT/quality16k" --methods full_cache effective_support_routed snapkv_mla_smoothed ;;
  analyze16k)
    "${entry[@]}" analyze --samples-json "$OUTPUT_ROOT/inputs16k/samples.json" \
      --run-dirs "$OUTPUT_ROOT/quality16k" --output-dir "$OUTPUT_ROOT/analysis16k" ;;
  prepare32k)
    "${entry[@]}" prepare --model-path "$MODEL_PATH" --output-dir "$OUTPUT_ROOT/inputs32k" \
      --tasks repobench-p --contexts 32768 --min-input-tokens 32768 --samples-per-task 20 ;;
  quality32k)
    "${entry[@]}" run --model-path "$MODEL_PATH" --samples-json "$OUTPUT_ROOT/inputs32k/samples.json" \
      --output-dir "$OUTPUT_ROOT/quality32k" --methods full_cache effective_support_routed snapkv_mla_smoothed ;;
  analyze32k)
    "${entry[@]}" analyze --samples-json "$OUTPUT_ROOT/inputs32k/samples.json" \
      --run-dirs "$OUTPUT_ROOT/quality32k" --output-dir "$OUTPUT_ROOT/analysis32k" ;;
  niah)
    python -m experiments.decision_grade.long_context_niah --model-path "$MODEL_PATH" \
      --output-dir "$OUTPUT_ROOT/niah16k32k" --contexts 16384 32768 --trials-per-depth 10 \
      --conditions full_cache carvekv_fixed_60 snapkv_mla_adapted_fixed_60 ;;
  *)
    printf '%s\n' 'Tasks: prepare8k pilot anchors ablations baselines analyze8k prepare16k quality16k analyze16k prepare32k quality32k analyze32k niah'
    exit 2 ;;
esac
