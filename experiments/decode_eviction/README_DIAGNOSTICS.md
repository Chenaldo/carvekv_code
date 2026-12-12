# Offline decode attention diagnostics

This runner addresses RQ1 using **full-cache, actual head-mean attention**. It measures cross-layer agreement and forecasts future attention importance on the same original prompt-token cohort. Future attention is an offline reference only; it never feeds a model eviction policy. These are attention diagnostics, not value-aware scores, model-quality measurements, or evidence that compressed decode preserves quality.

Run from the repository root on hardware with enough memory for the complete BF16 model and full growing KV cache:

```powershell
python -m experiments.decode_eviction.diagnostics --model-path . --data examples.jsonl --output results/rq1 --prompt-tokens 8192 --decode-tokens 512 --layers 4 6 8 12 16 --horizons 1 16 64 --lags 1 16 64 --keep-ratio .25 --decay .99 --position-bins 4 --samples 10
```

The output directory must be new. The local 8 GB GPU is insufficient for this full-model run; no 16B checkpoint result is claimed. Loading uses `experiments.decision_grade.common.load_local_model`, which explicitly loads the instrumented local source. BF16, eager attention, batch size one, and disabled decode eviction define this protocol.

Input is JSONL with `{ "id": "sample-1", "text": "...", "continuation": "..." }`. The continuation field is optional. The joined text is tokenized **once** without special tokens, then split at `--prompt-tokens`; this numerical split, rather than the text-field boundary, defines the prompt. Every example needs at least prompt length plus decode length tokens. Decode inputs are teacher forced. Prefill requests no attention output, avoiding a returned prompt-length-squared tensor. Each subsequent call processes one token with its absolute position and an all-ones mask spanning the complete physical cache. The first recorded query is the first continuation token; no prefill query enters the EMA.

Each example produces `trace_00000.npy` and `diagnostics_00000.json`; a run-level `manifest.json` records parameters, environment, source state, signal, and reference definition. Traces are FP32 memory-mapped arrays with dimensions `[decode step, selected layer, original prompt position]`. Head means retain the original softmax scale; they are not renormalized over the prompt. Generated tokens remain in the model cache but are excluded from the analyzed cohort.

The report contains:

- Same-query, pairwise cross-layer Spearman correlation and top-k Jaccard, averaged across decode steps. Spearman uses average ranks for ties; constant vectors have undefined correlation, reported as null and excluded from its mean, with defined observation counts.
- Per-layer temporal agreement at each requested lag. Lower top-k Jaccard indicates more drift. No incomplete lag pairs enter a mean.
- Exposure-normalized causal EMA for each selected layer, and a committee predictor using the core rank-coverage reducer: half the mean of all layer percentile ranks plus half the mean of the top two layer ranks per token. Percentile ranks use ascending stable ordinal ties, matching the core. Final top-k selection uses descending stable scores, preferring earlier positions on ties.
- Forecasts against the sum of actual attention at steps `t+1` through `t+H`, averaged across selected layers. Prediction at `t` uses observations through `t` only. Reported quality includes rank correlation, top-k Jaccard, and future attention mass retained by the predicted `ceil(keep_ratio * cohort_size)` positions. Mass is divided by future mass **within the analyzed cohort**. An explicitly offline oracle shows the best retained mass at that same budget; it is not a deployable method. All predictors use the same future target.
- Strict complete horizons: for T recorded queries and horizon H, only `max(0,T-H)` origins qualify. Tail origins are excluded rather than silently shortened. Empty groups have null metrics.
- Optional contiguous bins by **original prompt position**, each with the same diagnostics and its own proportional keep budget. These control prompt-position cohorts; they do not establish generated-token age controls or compare prompt tokens with generated tokens.

Statistics are per example; cross-example weighting and uncertainty estimation are left to downstream analysis. These observations can motivate a hypothesis about useful persistence but cannot establish causality or choose hyperparameters on a held-out evaluation set without a separate protocol.

Storage is `4 * decode_tokens * selected_layers * prompt_tokens` bytes per example, capped by `--max-trace-mib` (512 MiB by default). Analysis additionally materializes an FP64 EMA of twice that size, plus sorting and validation temporaries. Position bins are analyzed sequentially. Single-query eager attention is still returned for every model layer, and eager prefill has its usual working-memory requirements even though attention outputs are disabled. This diagnostic runner is not a performance benchmark.

CPU verification:

```powershell
python -m unittest experiments.decode_eviction.tests.test_diagnostics -v
python -m experiments.decode_eviction.diagnostics --help
```

Tests cover known identical/reversed ranks, ties, rank coverage, future-only forecasting references with causal predictors, strict horizon boundaries, position bins, lag drift, and a real randomly initialized tiny-model full-cache attention trace. Tiny-model tests establish plumbing, not checkpoint-scale scientific findings.
