"""Run and report two paired LongBench follow-up experiments."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from .. import rebuttal_longbench as engine
from . import budget_calibration_compact as compact, budget_extension as extension
from . import conditions
from .budget_tuning import BASE, ORIGINAL, SNAP, quality, read, sample_key

OUT = BASE / 'budget_followup'
CAP = 'carvekv_tail_cap75'
COMMITTEE3 = 'v2_committee3'


def cap_quota(original_route):
    def route(tail_scores, keep_count):
        _, support, quota = original_route(tail_scores, keep_count)
        keep_count = int(keep_count)
        quota = min(quota, 3 * keep_count // 4)
        return quota / keep_count if keep_count else 0.0, support, quota
    return route


def cap_identity():
    return {'method': CAP, 'max_tail_fraction': 0.75, 'sha256': engine.file_hash(__file__)}


def run_cap():
    import modeling_deepseek as model_code

    args = engine.build_parser().parse_args([
        'run', '--model-path', '.', '--device', 'cuda:0', '--device-map', 'two_gpu',
        '--split-layer', '14', '--samples-json', str(extension.SAMPLES),
        '--output-dir', str(OUT / 'run40'), '--retained-ratio', '0.4', '--methods', ORIGINAL,
    ])
    args.methods = [CAP]

    def configure(model, method, target, **kwargs):
        if method != CAP:
            raise ValueError(f'Unexpected cap experiment method: {method}')
        metadata = conditions.configure(model, ORIGINAL, target, **kwargs)
        return {**metadata, 'method': CAP, 'max_tail_fraction': 0.75}

    check = engine.check_identity

    def check_manifest(path, identity):
        extension_sha = {name: engine.file_hash(Path(__file__).with_name(name))
                         for name in ('run_quality.py', 'conditions.py')}
        check(path, {**identity, 'v2_extension_sha': extension_sha, 'followup': cap_identity()})

    with (patch.object(model_code, '_effective_support_route', cap_quota(model_code._effective_support_route)),
          patch.object(engine, 'configure_method', configure),
          patch.object(engine, 'check_identity', check_manifest)):
        return engine.run(args)


def read_run(directory, methods, samples, budget, *, capped=False):
    directory = Path(directory)
    manifest = read(directory / 'manifest.json')
    if (not read(directory / 'status.json')['complete'] or manifest['samples_sha'] != samples['samples_sha']
            or manifest['contexts'] != [8192] or manifest['retained_ratio'] != budget / 100
            or set(manifest['methods']) != set(methods)):
        raise ValueError(f'Incomplete or incompatible run: {directory}')
    if capped and manifest.get('followup') != cap_identity():
        raise ValueError(f'Unrecognized cap protocol: {directory}')
    with (directory / 'predictions.jsonl').open(encoding='utf-8') as f:
        rows = [json.loads(line) for line in f]
    if not engine.validate_records(rows, samples['samples'], [8192], methods):
        raise ValueError(f'Missing prediction records: {directory}')
    if capped:
        for row in rows:
            router = row['eviction_stats'].get('router', {})
            if (row['method_metadata'].get('max_tail_fraction') != 0.75 or not router
                    or router['tail_quota'] > 3 * router['original_mid_keep'] // 4):
                raise ValueError(f'Cap not applied: {sample_key(row)}')
    return {k: v for k, v in manifest.items() if k not in ('methods', 'followup')}, rows


def compare(budget, samples):
    if budget == 40:
        old_dir, old_methods, new_method = extension.OUT / 'budget40', (ORIGINAL, SNAP), CAP
        pairs = [(CAP, ORIGINAL), (CAP, SNAP), (ORIGINAL, SNAP)]
    else:
        old_dir, old_methods, new_method = compact.OUT / 'confirm60', (COMMITTEE3, SNAP), ORIGINAL
        pairs = [(COMMITTEE3, ORIGINAL), (COMMITTEE3, SNAP), (ORIGINAL, SNAP)]
    old_protocol, old = read_run(old_dir, old_methods, samples, budget)
    new_protocol, new = read_run(OUT / f'run{budget}', (new_method,), samples, budget, capped=budget == 40)
    if old_protocol != new_protocol:
        raise ValueError('Old and new runs use different evaluation protocols')
    methods = (*old_methods, new_method)
    engine.validate_records(old + new, samples['samples'], [8192], methods)
    inputs = {sample_key(s): s for s in samples['samples']}
    lookup = {}
    for row in old + new:
        key = sample_key(row)
        s = inputs[key]
        if (row['answers'] != s['answers'] or row['effective_tokens'] != len(s['token_ids'])
                or row['stratum'] != s['stratum']):
            raise ValueError(f'Prediction does not match frozen input: {key}')
        lookup[key, row['method']] = row['score']
    tasks = sorted({key[0] for key in inputs})
    results = []
    for a, b in pairs:
        deltas = [np.array([lookup[k, a] - lookup[k, b] for k in inputs if k[0] == task])
                  for task in tasks]
        rng = np.random.default_rng(2027)
        boot = np.mean([rng.choice(v, (10000, len(v))).mean(axis=1) for v in deltas], axis=0)
        results.append(dict(method=a, reference=b, delta=float(np.mean([v.mean() for v in deltas])),
                            ci95=np.quantile(boot, [.025, .975]).tolist(),
                            task_deltas={t: float(v.mean()) for t, v in zip(tasks, deltas)}))
    result = dict(budget=budget, samples=len(inputs), samples_sha=samples['samples_sha'], comparisons=results)
    engine.atomic_write_json(OUT / f'comparison{budget}.json', result)
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('run', 'report'))
    parser.add_argument('--budget', type=int, required=True, choices=(40, 60))
    args = parser.parse_args()
    budget = args.budget
    samples = extension.verify_samples() if budget == 40 else compact.verify_fresh()
    if budget == 60:
        policy = read(compact.POLICY)
        if policy['fresh_sha'] != samples['samples_sha'] or policy['selected']['60'] != COMMITTEE3:
            raise ValueError('Expected the locked three-layer 60% run on this cohort')
    if args.command == 'report':
        compare(budget, samples)
    elif budget == 40:
        read_run(extension.OUT / 'budget40', (ORIGINAL, SNAP), samples, budget)
        return run_cap()
    else:
        read_run(compact.OUT / 'confirm60', (COMMITTEE3, SNAP), samples, budget)
        quality(60, compact.FRESH, OUT / 'run60', (ORIGINAL,))


if __name__ == '__main__':
    raise SystemExit(main())
