"""Offline full-cache prompt-token attention diagnostics (never an online selector)."""
from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


def average_ranks(values):
    """Zero-based midranks for tie-aware Spearman correlation."""
    values = np.asarray(values)
    order = np.argsort(values, kind='stable')
    ranks = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        ranks[order[start:end]] = (start + end - 1) / 2
        start = end
    return ranks


def spearman(left, right):
    a, b = average_ranks(left), average_ranks(right)
    a -= a.mean()
    b -= b.mean()
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom else None


def top_indices(values, k):
    # Final core selection breaks equal scores in favor of earlier positions.
    return np.argsort(-np.asarray(values), kind='stable')[:k]


def topk_jaccard(left, right, k):
    a, b = set(top_indices(left, k)), set(top_indices(right, k))
    return len(a & b) / len(a | b)


def rank_coverage(scores):
    """Core reducer: half layer-mean rank, half top-two layer-mean rank.

    Unlike correlation, this uses stable ordinal ties to match the online core.
    """
    scores = np.asarray(scores)
    ranks = np.argsort(np.argsort(scores, axis=-1, kind='stable'), axis=-1, kind='stable')
    ranks = ranks / max(1, scores.shape[-1] - 1)
    top_count = min(2, len(scores))
    return .5 * ranks.mean(0) + .5 * np.sort(ranks, axis=0)[-top_count:].mean(0)


def causal_ema(trace, decay):
    """Predictor at t uses attention through t only; exposure-normalized EMA."""
    if not 0 <= decay < 1:
        raise ValueError('decay must be in [0, 1)')
    result = np.empty_like(trace, dtype=np.float64)
    state = np.zeros(trace.shape[1:], dtype=np.float64)
    exposure = 0.
    for step in range(len(trace)):
        state = decay * state + (1 - decay) * trace[step]
        exposure = decay * exposure + (1 - decay)
        result[step] = state / exposure
    return result


def forecast_rows(trace, horizons, *, keep_ratio, decay, layers=None):
    """Yield complete-horizon forecasts; all future data is diagnostic reference."""
    trace = np.asarray(trace)
    layers = list(range(trace.shape[1])) if layers is None else layers
    k = max(1, math.ceil(trace.shape[-1] * keep_ratio))
    ema = causal_ema(trace, decay)
    rows = []
    for step in range(len(trace)):
        predictors = [(f'single_ema:{layer}', ema[step, i]) for i, layer in enumerate(layers)]
        predictors.append(('committee_ema', rank_coverage(ema[step])))
        for horizon in horizons:
            if step + horizon >= len(trace):
                continue
            future = trace[step + 1:step + horizon + 1].mean(axis=1).sum(axis=0)
            mass = float(future.sum())
            for name, prediction in predictors:
                rows.append(dict(step=step, horizon=horizon, future_steps=horizon,
                                 predictor=name, spearman=spearman(prediction, future),
                                 jaccard=topk_jaccard(prediction, future, k),
                                 kept_future_mass=float(future[top_indices(prediction, k)].sum() / mass) if mass else None,
                                 offline_oracle_kept_future_mass=float(future[top_indices(future, k)].sum() / mass) if mass else None))
    return rows


def _mean(rows, key):
    values = [row[key] for row in rows if row[key] is not None]
    return float(np.mean(values)) if values else None


def _cohort_report(trace, layers, horizons, lags, keep_ratio, decay):
    k = max(1, math.ceil(trace.shape[-1] * keep_ratio))
    cross = []
    for i, j in itertools.combinations(range(len(layers)), 2):
        rows = [dict(spearman=spearman(step[i], step[j]),
                     jaccard=topk_jaccard(step[i], step[j], k)) for step in trace]
        cross.append(dict(layers=[layers[i], layers[j]], observations=len(rows),
                          spearman_defined=sum(r['spearman'] is not None for r in rows),
                          spearman=_mean(rows, 'spearman'), jaccard=_mean(rows, 'jaccard')))
    drift = []
    for lag in lags:
        for i, layer in enumerate(layers):
            rows = [dict(spearman=spearman(trace[t, i], trace[t + lag, i]),
                         jaccard=topk_jaccard(trace[t, i], trace[t + lag, i], k))
                    for t in range(max(0, len(trace) - lag))]
            drift.append(dict(layer=layer, lag=lag, observations=len(rows),
                              spearman_defined=sum(r['spearman'] is not None for r in rows),
                              spearman=_mean(rows, 'spearman'), jaccard=_mean(rows, 'jaccard')))
    forecasts = forecast_rows(trace, horizons, keep_ratio=keep_ratio, decay=decay, layers=layers)
    forecast_summary = []
    for horizon in horizons:
        groups = []
        for name in [f'single_ema:{layer}' for layer in layers] + ['committee_ema']:
            rows = [r for r in forecasts if r['horizon'] == horizon and r['predictor'] == name]
            groups.append(dict(predictor=name, observations=len(rows),
                               spearman_defined=sum(r['spearman'] is not None for r in rows),
                               **{key: _mean(rows, key) for key in ('spearman', 'jaccard', 'kept_future_mass', 'offline_oracle_kept_future_mass')}))
        forecast_summary.append(dict(horizon=horizon, valid_origins=max(0, len(trace) - horizon),
                                     excluded_origins=min(len(trace), horizon), predictors=groups))
    return dict(cohort_tokens=trace.shape[-1], kept_tokens=k, cross_layer=cross,
                temporal_drift=drift, forecast_horizons=forecast_summary)


def analyze_trace(trace, *, layers, horizons, lags, keep_ratio=.25, decay=.99, position_bins=0):
    """Analyze [decode step, layer, original prompt position] attention."""
    trace = np.asarray(trace)
    if trace.ndim != 3 or min(trace.shape) < 1 or trace.shape[1] != len(layers):
        raise ValueError('trace must have nonempty [step, layer, prompt position] dimensions')
    if not np.isfinite(trace).all() or (trace < 0).any():
        raise ValueError('attention must be finite and nonnegative')
    if not 0 < keep_ratio <= 1 or not 0 <= decay < 1:
        raise ValueError('keep_ratio must be in (0,1], decay in [0,1)')
    if any(h < 1 for h in horizons) or any(lag < 1 for lag in lags):
        raise ValueError('horizons and lags must be positive')
    if not 0 <= position_bins <= trace.shape[-1]:
        raise ValueError('position_bins must be between zero and prompt length')
    report = _cohort_report(trace, layers, horizons, lags, keep_ratio, decay)
    report['position_bins'] = []
    if position_bins:
        for positions in np.array_split(np.arange(trace.shape[-1]), position_bins):
            start, end = int(positions[0]), int(positions[-1]) + 1
            report['position_bins'].append(dict(start=start, end_exclusive=end,
                **_cohort_report(trace[:, :, start:end], layers, horizons, lags, keep_ratio, decay)))
    return report


def collect_trace(model, prompt, continuation, *, layers, device, destination):
    """Write FP32 headmean attention to .npy without a prefill Q x K tensor."""
    import torch
    model.configure_decode_eviction(enabled=False)
    trace = np.lib.format.open_memmap(destination, mode='w+', dtype=np.float32,
                                     shape=(len(continuation), len(layers), len(prompt)))
    with torch.inference_mode():
        prompt_tensor = torch.tensor([prompt], dtype=torch.long, device=device)
        output = model(input_ids=prompt_tensor, attention_mask=torch.ones_like(prompt_tensor),
                       position_ids=torch.arange(len(prompt), device=device).unsqueeze(0),
                       use_cache=True, output_attentions=False, return_dict=True)
        cache = output.past_key_values
        del output
        for step, token in enumerate(continuation):
            position = len(prompt) + step
            output = model(input_ids=torch.tensor([[token]], device=device),
                           attention_mask=torch.ones((1, position + 1), dtype=torch.long, device=device),
                           position_ids=torch.tensor([[position]], device=device), past_key_values=cache,
                           use_cache=True, output_attentions=True, return_dict=True)
            cache = output.past_key_values
            for column, layer in enumerate(layers):
                attention = output.attentions[layer]
                if attention is None or attention.shape[-2:] != (1, position + 1):
                    raise RuntimeError('expected actual eager full-cache single-query attention')
                trace[step, column] = attention[0, :, 0, :len(prompt)].float().mean(0).cpu().numpy()
            del output
    trace.flush()
    return trace


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path', required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='New output directory')
    parser.add_argument('--prompt-tokens', type=int, default=8192)
    parser.add_argument('--decode-tokens', type=int, default=512)
    parser.add_argument('--layers', type=int, nargs='+', required=True, help='Zero-based selected layers')
    parser.add_argument('--horizons', type=int, nargs='+', default=[1, 16, 64])
    parser.add_argument('--lags', type=int, nargs='+', default=[1, 16, 64])
    parser.add_argument('--keep-ratio', type=float, default=.25)
    parser.add_argument('--decay', type=float, default=.99)
    parser.add_argument('--position-bins', type=int, default=0)
    parser.add_argument('--samples', type=int, default=10)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--max-trace-mib', type=float, default=512,
                        help='Per-example stored FP32 trace size limit; analysis also allocates FP64 EMA')
    args = parser.parse_args(argv)
    if min(args.prompt_tokens, args.decode_tokens, args.samples) < 1:
        parser.error('prompt-tokens, decode-tokens, and samples must be positive')
    if not 0 < args.keep_ratio <= 1 or not 0 <= args.decay < 1:
        parser.error('keep-ratio must be in (0,1], decay in [0,1)')
    if not 0 <= args.position_bins <= args.prompt_tokens:
        parser.error('position-bins must be between zero and prompt-tokens')
    if min(args.horizons + args.lags) < 1 or len(set(args.layers)) != len(args.layers) or min(args.layers) < 0:
        parser.error('layers must be unique and nonnegative; horizons/lags positive')
    trace_bytes = args.decode_tokens * len(args.layers) * args.prompt_tokens * 4
    if trace_bytes > args.max_trace_mib * 1024 ** 2:
        parser.error(f'trace requires {trace_bytes} bytes; increase --max-trace-mib explicitly')
    examples, seen = [], set()
    for line in args.data.read_text(encoding='utf-8-sig').splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        sample_id = str(row['id'])
        if sample_id in seen:
            parser.error(f'duplicate sample id: {sample_id}')
        if not isinstance(row['text'], str) or not isinstance(row.get('continuation', ''), str):
            parser.error('text and continuation must be strings')
        seen.add(sample_id)
        examples.append(row)
    if not examples:
        parser.error('empty dataset')
    from experiments.decision_grade.common import load_local_model, collect_environment, atomic_write_json
    args.output.mkdir(parents=True, exist_ok=False)
    model, tokenizer = load_local_model(args.model_path, dtype='bf16', device=args.device)
    if getattr(model.config, '_attn_implementation', 'eager') != 'eager':
        raise RuntimeError('diagnostics require eager attention; configure checkpoint accordingly')
    if max(args.layers) >= model.config.num_hidden_layers:
        parser.error('selected layer exceeds model depth')
    atomic_write_json(args.output / 'manifest.json', dict(parameters={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        environment=collect_environment(), signal='actual_attention_headmean', cache='full', dtype='bf16',
        cohort='original_prompt_positions_only', future_reference='offline_only',
        forecast_target='subsequent_H_steps_sum_of_selected_layers_mean_attention', trace_bytes=trace_bytes))
    for index, row in enumerate(examples[:args.samples]):
        ids = tokenizer.encode(row['text'] + row.get('continuation', ''), add_special_tokens=False)
        if len(ids) < args.prompt_tokens + args.decode_tokens:
            raise ValueError(f"insufficient tokens for example {row['id']}")
        trace_path = args.output / f'trace_{index:05d}.npy'
        trace = collect_trace(model, ids[:args.prompt_tokens], ids[args.prompt_tokens:args.prompt_tokens + args.decode_tokens],
                              layers=args.layers, device=args.device, destination=trace_path)
        report = analyze_trace(trace, layers=args.layers, horizons=args.horizons, lags=args.lags,
                               keep_ratio=args.keep_ratio, decay=args.decay, position_bins=args.position_bins)
        atomic_write_json(args.output / f'diagnostics_{index:05d}.json', dict(id=str(row['id']), trace=trace_path.name, **report))
        del trace


if __name__ == '__main__':
    main()
