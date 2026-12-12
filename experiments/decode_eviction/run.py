"""Fixed-budget incremental decode experiments; run with ``python -m ...run``."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import inspect
import json
import math
from pathlib import Path
import random
import statistics
import tempfile
import time

METHODS = ('full_cache', 'prefill_only', 'streaming', 'random', 'h2o', 'single_ema', 'committee_ema')


def validate_protocol(*, max_cache_entries, eviction_chunk, sink_tokens, recent_tokens):
    if not 0 < eviction_chunk < max_cache_entries:
        raise ValueError('eviction_chunk must be in (0, max_cache_entries)')
    if sink_tokens < 0 or recent_tokens < 1:
        raise ValueError('sink must be nonnegative and recent window must be positive')
    if max_cache_entries - eviction_chunk <= sink_tokens + recent_tokens:
        raise ValueError('low watermark must exceed protected sink + recent entries')


def read_examples(path):
    rows = []
    seen = set()
    for line in Path(path).read_text(encoding='utf-8-sig').splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        sample_id = str(row['id'])
        if sample_id in seen:
            raise ValueError(f'duplicate sample id: {sample_id}')
        if not isinstance(row['text'], str) or not isinstance(row.get('continuation', ''), str):
            raise ValueError('text and continuation must be strings')
        row['id'] = sample_id
        rows.append(row)
        seen.add(sample_id)
    if not rows:
        raise ValueError('empty input dataset')
    return rows


def split_tokens(tokenizer, row, prompt_tokens, decode_tokens):
    # Tokenize the joined string once: independent tokenization can change BPE boundaries.
    ids = tokenizer.encode(row['text'] + row.get('continuation', ''), add_special_tokens=False)
    if len(ids) < prompt_tokens + decode_tokens:
        raise ValueError(f"insufficient tokens for sample {row.get('id', '?')}: {len(ids)}")
    return ids[:prompt_tokens], ids[prompt_tokens:prompt_tokens + decode_tokens]


def summarize(rows):
    results = []
    for method in sorted({r['method'] for r in rows}):
        group = [r for r in rows if r['method'] == method]
        tokens = sum(r.get('tokens', 0) for r in group)
        seconds = sum(r['decode_seconds'] for r in group)
        result = dict(method=method, trajectories=len(group), tokens=tokens,
                      max_cache_bytes=max(r['max_cache_bytes'] for r in group),
                      mean_cache_bytes=statistics.mean(r['mean_cache_bytes'] for r in group),
                      decode_forwards_per_second=(sum(r['decode_forwards'] for r in group) / seconds if seconds else None))
        if tokens and all('nll_sum' in r for r in group):
            result['nll'] = sum(r['nll_sum'] for r in group) / tokens
            result['ppl'] = math.exp(result['nll']) if result['nll'] < 700 else None
        kl_tokens = sum(r.get('kl_tokens', 0) for r in group)
        if kl_tokens:
            result['reference_kl'] = sum(r.get('kl_sum', 0) for r in group) / kl_tokens
        results.append(result)
    return results


def _cache_bytes(cache):
    from modeling_deepseek import _cache_get_layer, _cache_layer_count
    return sum(t.numel() * t.element_size() for i in range(_cache_layer_count(cache))
               for t in _cache_get_layer(cache, i))


def _sync(device):
    if device.type == 'cuda':
        import torch
        torch.cuda.synchronize(device)


def _configure(model, method, config):
    # All compressed methods use the model's identical hard prefill selector.
    model.configure_decode_eviction(enabled=method != 'full_cache',
                                    policy='committee_ema' if method == 'full_cache' else method,
                                    **config)


def _snapshot(model, cache, device):
    import torch
    stats = model.get_decode_eviction_stats(cache) or {}
    data_bytes = _cache_bytes(cache)
    return dict(cache_entries=int(cache.get_seq_length()), cache_data_bytes=data_bytes,
                metadata_bytes=int(stats.get('metadata_bytes', 0)),
                resident_cache_bytes=data_bytes + int(stats.get('metadata_bytes', 0)),
                evictions=int(stats.get('evictions', 0)),
                last_evicted=int(stats.get('last_evicted', 0)),
                cuda_allocated_bytes=int(torch.cuda.memory_allocated(device)) if device.type == 'cuda' else None,
                cuda_peak_allocated_bytes=int(torch.cuda.max_memory_allocated(device)) if device.type == 'cuda' else None)


@contextmanager
def _final_logits_only(model):
    """Limit vocabulary projection to the last position; keep model math unchanged."""
    handle = None
    if hasattr(model, 'lm_head'):
        handle = model.lm_head.register_forward_pre_hook(lambda module, args: (args[0][:, -1:, :], *args[1:]))
    try:
        yield
    finally:
        if handle is not None:
            handle.remove()


def trajectory(model, prompt, continuation, *, method, config, mode='teacher', reference=None,
               reference_writer=None, stop_eos=None, trace_callback=None, prediction_callback=None):
    """One prefill plus T-1 single-token forwards; evaluation uses T predictions.

    reference is a disk-backed [T,V] array of full-cache FP32 log probabilities.
    Timings cover model forwards (including policy work), not KL or serialization.
    """
    import torch
    device = next(model.parameters()).device
    _configure(model, method, config)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    prompt_tensor = torch.tensor([prompt], dtype=torch.long, device=device)
    traces = []
    nll_sum = kl_sum = 0.0
    tokens = []
    cached_stats = None
    eos_ids = set() if stop_eos is None else ({stop_eos} if isinstance(stop_eos, int) else set(stop_eos))
    with torch.inference_mode(), _final_logits_only(model):
        _sync(device)
        start = time.perf_counter()
        out = model(input_ids=prompt_tensor, attention_mask=torch.ones_like(prompt_tensor),
                    position_ids=torch.arange(len(prompt), device=device).unsqueeze(0), use_cache=True)
        _sync(device)
        prefill_seconds = time.perf_counter() - start
        past = out.past_key_values
        prefill_stats = _snapshot(model, past, device)
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        decode_seconds = 0.0
        latencies = []
        for index in range(len(continuation)):
            logp = (out.logits[0, -1].detach().cpu().float().log_softmax(-1)
                    if mode == 'teacher' or reference_writer is not None else None)
            if reference_writer is not None:
                reference_writer[index] = logp.cpu().numpy()
            step_nll = step_kl = None
            if mode == 'teacher':
                token = int(continuation[index])
                step_nll = -float(logp[token])
                nll_sum += step_nll
                if reference is not None:
                    full_logp = torch.from_numpy(reference[index].copy())
                    step_kl = float((full_logp.exp() * (full_logp - logp)).sum())
                    kl_sum += step_kl
            elif mode == 'replay':
                token = int(continuation[index])
            else:
                token = int(out.logits[0, -1].argmax())
            tokens.append(token)
            if prediction_callback is not None:
                prediction_callback(dict(prediction_index=index, target_position=len(prompt)+index, nll=step_nll, reference_kl=step_kl))
            if mode == 'generate' and token in eos_ids:
                break
            if index + 1 == len(continuation):
                break
            previous_evictions = int((cached_stats or prefill_stats)['evictions'])
            inp = torch.tensor([[token]], dtype=torch.long, device=device)
            mask = torch.ones((1, past.get_seq_length() + 1), dtype=torch.long, device=device)
            position = torch.tensor([[len(prompt) + index]], dtype=torch.long, device=device)
            _sync(device)
            start = time.perf_counter()
            out = model(input_ids=inp, attention_mask=mask, position_ids=position,
                        past_key_values=past, use_cache=True)
            _sync(device)
            latency = time.perf_counter() - start
            decode_seconds += latency
            latencies.append(latency)
            past = out.past_key_values
            cached_stats = _snapshot(model, past, device)
            trace = dict(decode_step=index + 1, input_position=len(prompt) + index,
                         latency_seconds=latency, eviction_event=cached_stats['evictions'] > previous_evictions,
                         **cached_stats)
            traces.append(trace)
            if trace_callback is not None:
                trace_callback(trace)
    memories = [prefill_stats['resident_cache_bytes']] + [r['resident_cache_bytes'] for r in traces]
    sorted_latency = sorted(latencies)
    def percentile(q):
        return sorted_latency[min(len(sorted_latency)-1, math.ceil(q*len(sorted_latency))-1)] if sorted_latency else None
    result = dict(method=method, tokens=len(tokens), generated_ids=tokens,
                  prefill_seconds=prefill_seconds, decode_seconds=decode_seconds,
                  decode_forwards=len(latencies), latency_p50_seconds=percentile(.5), latency_p95_seconds=percentile(.95),
                  prefill_stats=prefill_stats, final_stats=cached_stats or prefill_stats,
                  max_cache_bytes=max(memories), mean_cache_bytes=statistics.mean(memories),
                  final_cache_bytes=memories[-1],
                  cuda_decode_peak_allocated_bytes=int(torch.cuda.max_memory_allocated(device)) if device.type == 'cuda' else None)
    if mode == 'teacher':
        result.update(nll_sum=nll_sum, kl_sum=kl_sum, kl_tokens=len(tokens) if reference is not None else 0)
    return result


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-path', required=True)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--mode', choices=('teacher', 'generate', 'system'), default='teacher')
    p.add_argument('--methods', nargs='+', choices=METHODS, default=['full_cache','single_ema','committee_ema'])
    p.add_argument('--prompt-tokens', type=int, default=8192)
    p.add_argument('--decode-tokens', type=int, default=2048)
    p.add_argument('--max-cache-entries', type=int, default=4096)
    p.add_argument('--eviction-chunk', type=int, default=128)
    p.add_argument('--sink-tokens', type=int, default=4)
    p.add_argument('--recent-tokens', type=int, default=128)
    p.add_argument('--decay', type=float, default=.99)
    p.add_argument('--score-layers', nargs='+', type=int, default=None)
    p.add_argument('--online-score-layers', nargs='+', type=int, default=None,
                   help='online scoring override; prefill committee remains --score-layers')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--samples', type=int, default=10)
    p.add_argument('--repetitions', type=int, default=1)
    p.add_argument('--warmups', type=int, default=1)
    p.add_argument('--device', default='cuda')
    p.add_argument('--dtype', choices=('bf16','fp16','fp32'), default='bf16')
    p.add_argument('--stop-at-eos', action='store_true', help='generate mode only; system mode always fixes length')
    p.add_argument('--no-kl', action='store_true', help='skip temporary full-cache FP32 reference distributions')
    return p


def main(argv=None):
    import numpy as np
    from experiments.decision_grade.common import load_local_model, seed_everything, collect_environment, atomic_write_json
    args = build_parser().parse_args(argv)
    validate_protocol(max_cache_entries=args.max_cache_entries, eviction_chunk=args.eviction_chunk,
                      sink_tokens=args.sink_tokens, recent_tokens=args.recent_tokens)
    if min(args.prompt_tokens,args.decode_tokens,args.samples,args.repetitions) < 1 or args.warmups < 0:
        raise ValueError('token counts, samples and repetitions must be positive; warmups nonnegative')
    if args.stop_at_eos and args.mode != 'generate':
        raise ValueError('--stop-at-eos is only valid for generate mode')
    if len(set(args.methods)) != len(args.methods):
        raise ValueError('methods must be unique')
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError('output directory is not empty; use a fresh directory')
    rows = read_examples(args.data)[:args.samples]
    args.output.mkdir(parents=True, exist_ok=True)
    seed_everything(args.seed)
    model, tokenizer = load_local_model(args.model_path, dtype=args.dtype, device=args.device)
    if hasattr(model.config, '_attn_implementation') and model.config._attn_implementation != 'eager':
        raise ValueError('decode eviction requires eager MLA attention')
    config = dict(max_cache_entries=args.max_cache_entries, eviction_chunk=args.eviction_chunk,
                  sink_tokens=args.sink_tokens, recent_tokens=args.recent_tokens, decay=args.decay,
                  score_layers=args.score_layers, online_score_layers=args.online_score_layers, seed=args.seed)
    manifest = dict(arguments={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
                    environment=collect_environment(args.model_path),
                    model_source=inspect.getfile(type(model)),
                    model_source_sha256=hashlib.sha256(Path(inspect.getfile(type(model))).read_bytes()).hexdigest(),
                    dataset_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest(),
                    initialization='same hard prefill selector for all compressed methods',
                    timing='synchronized forward wall time; excludes metrics/IO; T positions use T-1 decode forwards; system replays identical ground-truth tokens',
                    reference_disk_bytes_per_sample=(args.decode_tokens*model.config.vocab_size*4 if args.mode=='teacher' and not args.no_kl else 0))
    atomic_write_json(args.output/'manifest.json', manifest)
    all_results = []
    for sample in rows:
        if args.mode in ('teacher', 'system'):
            prompt, target = split_tokens(tokenizer,sample,args.prompt_tokens,args.decode_tokens)
        else:
            ids = tokenizer.encode(sample['text'],add_special_tokens=False)
            if len(ids) < args.prompt_tokens:
                raise ValueError(f"insufficient prompt tokens: {sample['id']}")
            prompt,target = ids[:args.prompt_tokens], [0]*args.decode_tokens
        with tempfile.TemporaryDirectory(prefix='reference-',dir=args.output) as tmp:
            reference = None
            try:
                if args.mode == 'teacher' and not args.no_kl:
                    reference = np.lib.format.open_memmap(Path(tmp)/'full-logp.npy', mode='w+', dtype='float32',
                                                         shape=(len(target),model.config.vocab_size))
                    trajectory(model,prompt,target,method='full_cache',config=config,reference_writer=reference)
                    reference.flush()
                for repetition in range(args.repetitions):
                    order = list(args.methods)
                    random.Random(args.seed+repetition).shuffle(order)
                    for method in order:
                        for _ in range(args.warmups if args.mode=='system' else 0):
                            trajectory(model,prompt,target,method=method,config=config,mode='replay')
                        common = dict(sample_id=sample['id'], repetition=repetition, method=method)
                        with (args.output/'steps.jsonl').open('a',encoding='utf8') as trace_file, (args.output/'predictions.jsonl').open('a',encoding='utf8') as prediction_file:
                            def emit(trace):
                                trace_file.write(json.dumps({**common,**trace})+'\n')
                            def emit_prediction(prediction):
                                prediction_file.write(json.dumps({**common,**prediction})+'\n')
                            result = trajectory(model,prompt,target,method=method,config=config,
                                                mode={'teacher':'teacher','system':'replay','generate':'generate'}[args.mode],
                                                reference=reference,
                                                stop_eos=tokenizer.eos_token_id if args.stop_at_eos else None,
                                                trace_callback=emit, prediction_callback=emit_prediction)
                        generated_ids = result.pop('generated_ids')
                        if args.mode == 'generate':
                            result['generated_text'] = tokenizer.decode(generated_ids,skip_special_tokens=True)
                        result.update(common)
                        all_results.append(result)
                        with (args.output/'results.jsonl').open('a',encoding='utf8') as f:
                            f.write(json.dumps(result,ensure_ascii=False)+'\n')
                        atomic_write_json(args.output/'summary.json',summarize(all_results))
                        print(f"{sample['id']} {method} repetition={repetition} complete",flush=True)
            finally:
                if reference is not None:
                    reference.flush()
                    reference._mmap.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
