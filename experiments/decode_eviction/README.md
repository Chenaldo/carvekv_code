# Decode-stage CarveKV experiments

Run commands from the repository root. The runner loads `modeling_deepseek.py` explicitly through the existing local-model loader; it does not follow the checkpoint's old `auto_map` to `modeling_deepseek_test.py`.

## Input and assumptions

Use UTF-8 JSONL, one unique `id` per record:

```json
{"id":"document-001","text":"A sufficiently long natural-language or code document..."}
{"id":"document-002","text":"Another document...","continuation":"Optional following text..."}
```

For teacher forcing and system replay, `text + continuation` is tokenized **once**, without added special tokens. The first `--prompt-tokens` tokens form the prompt and the next `--decode-tokens` are ground-truth targets. The optional continuation field is a string concatenation convenience; it does not override the exact token split. Insufficient-length examples fail explicitly (no cycling/repetition/padding of evaluation text).

For free generation, only `text` is used; it must contain the requested prompt length. Plain prompts are used without automatic chat templates. Prepare task-appropriate templated input yourself before running instruction-following tasks.

The first implementation supports eager MLA, batch size one, no padding, and single-token incremental decoding. Use BF16 for the real checkpoint and FP32 for CPU tiny-model tests. The real 16B BF16 model requires substantially more than an 8 GB GPU; CPU unit tests are not quality or performance evidence.

## Quality comparison: fixed continuation

```powershell
python -m experiments.decode_eviction.run --model-path D:/DeepSeek-Coder-V2-Lite --data D:/data/continuations.jsonl --output results/decode-quality-8k-2k --mode teacher --prompt-tokens 8192 --decode-tokens 2048 --max-cache-entries 4096 --eviction-chunk 128 --recent-tokens 128 --methods full_cache prefill_only streaming random h2o single_ema committee_ema --samples 20
```

All compressed methods start with the same hard CarveKV prefill keep set at the low watermark. `full_cache` is uncompressed, and `prefill_only` keeps appending after the same compressed initialization: these two are reference curves, **not fixed-budget competitors**. `h2o` is an MLA-native cumulative-attention adaptation, not the official H2O implementation. `single_ema` uses the deepest configured online scoring layer; `committee_ema` uses every configured online layer. `--online-score-layers` overrides only the online committee, leaving the prefill `--score-layers` committee unchanged. When omitted, online layers default to the prefill committee. Prefill initialization still uses the same complete layer committee for all compressed policies.

Teacher-forced NLL/PPL is measured against fixed true targets, never model-generated text. Exact `KL(full || policy)` uses an incremental full-cache pass on the same targets and writes one FP32 log-probability row per position to a temporary disk-backed array. At vocabulary 102400 and continuation 2048 this requires about 0.78 GiB temporary disk per sample; at 8192 it requires about 3.13 GiB. Reference distributions are streamed back one row at a time and removed after that sample. `--no-kl` skips this reference pass and disk use when only NLL is needed. A full-cache reference can still exceed GPU memory; choose shorter lengths or use `--no-kl` rather than silently approximating the reference.

## Free generation

```powershell
python -m experiments.decode_eviction.run --model-path D:/DeepSeek-Coder-V2-Lite --data D:/data/prompts.jsonl --output results/decode-generations --mode generate --prompt-tokens 8192 --decode-tokens 2048 --methods single_ema committee_ema --stop-at-eos --samples 20
```

Outputs contain generated text. No generic task score is fabricated: score code, summary, retrieval or reasoning outputs with the relevant task evaluator. `--stop-at-eos` is optional and valid only in generation mode. Without it, generation runs a fixed number of token predictions, including past EOS, for explicit length control.

## System comparison

```powershell
python -m experiments.decode_eviction.run --model-path D:/DeepSeek-Coder-V2-Lite --data D:/data/prompts.jsonl --output results/decode-system --mode system --prompt-tokens 8192 --decode-tokens 2048 --methods streaming h2o single_ema committee_ema --warmups 5 --repetitions 30 --samples 1
```

System mode replays the same fixed ground-truth continuation tokens for every method, excluding NLL/KL computation. This controls the token-dependent MoE expert workload. Its input must contain prompt plus continuation tokens, just like teacher mode; no model greedy outputs determine the replay trajectory. Methods are shuffled reproducibly by repetition. Warmups execute a full trajectory and are excluded. The per-forward synchronized wall timer includes attention, scoring, eviction and model execution; excludes JSON IO, metric computation, and snapshot collection. Synchronization adds host overhead; report these as synchronized wall times, not CUDA-kernel-only timings. Vocabulary projection is limited to the last position for every method equally. A length T trajectory has T predictions, with its first prediction from prefill and T-1 decode forwards. Throughput uses the actual replay-forward count, not free-generation end-to-end tokens/s. Free generation remains available separately in generate mode. The final output token is not fed back into cache.

Decode CUDA peaks are reset after prefill. They include real transient model allocations; teacher NLL/KL are evaluated on CPU after copying only the final-position logits, so metric distributions do not remain in GPU memory during subsequent forwards. Use system mode for comparable performance peaks. Gather can temporarily allocate both old and new caches, so the logical entry cap is not a strict total GPU peak cap. The eager implementation still creates a quadratic prompt causal mask: start with 8K and verify memory before extending to 32K.

## Output

- `manifest.json`: full arguments, software/hardware provenance, model-source hash, dataset hash, initialization and timing definitions.
- `results.jsonl`: per-sample/repetition NLL sum and token count (teacher), KL sum, prefill/decode latency, p50/p95 decode latency, maximum/mean/final resident cache bytes, CUDA peaks, final policy stats; generated text in generation mode.
- `steps.jsonl`: per-decode-forward timing, true input position, resident latent/RoPE data bytes, tensor metadata bytes, cache length, eviction event and counters, current CUDA allocations/peak.
- `predictions.jsonl`: per-prediction NLL and KL for deterioration-vs-generation-length plots; these fields are null for non-teacher runs.
- `summary.json`: token-weighted corpus NLL/PPL and KL, total-forward/total-time throughput, trajectory-mean resident bytes, maximum resident bytes. Repetitions are not independent language-model samples; use sample-paired confidence intervals for quality and paired repetition deltas for systems. The runner does not claim statistical significance.

The mean cache byte measure is the arithmetic mean of prefill and post-forward snapshots, not a continuous time-weighted allocation integral. Different eviction chunks have the same maximum entry cap but different average resident bytes. Metadata is included in resident bytes, so equal entries do not imply equal total algorithm memory across policies.

Output directories must be empty. Results are append-written during a run, but there is no resume implementation; use a new directory for a restart. Failure is not silently dropped from a quality average.

## Suggested staged grid

1. Smoke: prompt 1024, decode 256, cap 512, chunk 32, recent 32, 2 samples.
2. First comparison: prompt 8192, decode 2048, cap 4096, chunk 128, 20 examples/domain (natural language and code separately).
3. Capacity: repeat with caps 2048/4096/8192, holding other parameters fixed and reporting average bytes.
4. Horizon: decode 512/2048/8192 only after the smaller experiment passes.
5. Ablations: chunk 1/32/128/256; recent 32/128/256; online score layers `--online-score-layers 16`, `8 16`, and `4 6 8 12 16`; decay 0/0.9/0.99. Do not run a full Cartesian product by default. Keep `--score-layers` fixed across online-layer ablations; that option defines prefill scoring and changing it would also change initialization.

## Tests

```powershell
python -m pytest experiments/decode_eviction/tests -q
python -m experiments.decode_eviction.run --help
```

Tests include exact teacher-forcing and system-replay alignment, reference KL, token-weighted aggregation, input validation, and CPU real tiny-model trajectories for full cache, prefill-only, and repeated committee eviction. They do not load checkpoint weights or download datasets.
