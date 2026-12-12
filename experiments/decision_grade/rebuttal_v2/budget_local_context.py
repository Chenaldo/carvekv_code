"""Test two ways of preserving local context at 40% retention."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from .. import rebuttal_longbench as engine
from . import budget_extension as extension, conditions
from .budget_followup import read_run
from .budget_tuning import BASE, ORIGINAL, SNAP, read, sample_key

OUT = BASE / 'budget_local_context'
BUDGET = 40
SMOOTH = 'carvekv_tail_smooth5'
RECENT = 'carvekv_recent128'
VARIANTS = (SMOOTH, RECENT)
OLD_METHODS = (ORIGINAL, SNAP)


def smooth_tail_scores(scores):
    from torch.nn.functional import avg_pool1d

    return avg_pool1d(scores.float().unsqueeze(1), kernel_size=5, stride=1,
                      padding=2, count_include_pad=False).squeeze(1)


def experiment_identity():
    return {'sha256': engine.file_hash(__file__), 'tail_smoothing_width': 5,
            'recent_tokens': 128}


def run(reference_protocol):
    import modeling_deepseek as model_code

    args = engine.build_parser().parse_args([
        'run', '--model-path', '.', '--device', 'cuda:0', '--device-map', 'two_gpu',
        '--split-layer', '14', '--samples-json', str(extension.SAMPLES),
        '--output-dir', str(OUT / 'run40'), '--retained-ratio', '0.4', '--methods', ORIGINAL,
    ])
    args.methods = list(VARIANTS)
    active_metadata = {}
    select = model_code._quota_select_indices
    check = engine.check_identity

    def configure(model, method, target, **kwargs):
        nonlocal active_metadata
        base = conditions.configure(model, ORIGINAL, target, **kwargs)
        recent = 128 if method == RECENT else 16
        for layer in model.model.layers:
            layer.self_attn.latent_eviction_recent_tokens = recent
        active_metadata = {**base, 'method': method, 'recent_tokens': recent,
                           'tail_smoothing_width': 5 if method == SMOOTH else 1,
                           'smoothed_selection_calls': 0}
        return active_metadata

    def select_indices(tail_scores, global_scores, tail_quota, keep_count):
        if active_metadata.get('method') == SMOOTH:
            tail_scores = smooth_tail_scores(tail_scores)
            active_metadata['smoothed_selection_calls'] += 1
        return select(tail_scores, global_scores, tail_quota, keep_count)

    def check_manifest(path, identity):
        extension_sha = {name: engine.file_hash(Path(__file__).with_name(name))
                         for name in ('run_quality.py', 'conditions.py')}
        protocol = {**identity, 'v2_extension_sha': extension_sha}
        if {k: v for k, v in protocol.items() if k != 'methods'} != reference_protocol:
            raise ValueError('Current engine does not match the existing budget40 protocol')
        check(path, {**protocol, 'followup': experiment_identity()})

    with (patch.object(model_code, '_quota_select_indices', select_indices),
          patch.object(engine, 'configure_method', configure),
          patch.object(engine, 'check_identity', check_manifest)):
        return engine.run(args)


def report(samples, reference_protocol, old_rows):
    directory = OUT / 'run40'
    protocol, new_rows = read_run(directory, VARIANTS, samples, BUDGET)
    if protocol != reference_protocol or read(directory / 'manifest.json').get('followup') != experiment_identity():
        raise ValueError('New results do not match the reference protocol or local variant definitions')
    all_rows = old_rows + new_rows
    methods = (*OLD_METHODS, *VARIANTS)
    if not engine.validate_records(all_rows, samples['samples'], [8192], methods):
        raise ValueError('Incomplete paired comparison')
    inputs = {sample_key(s): s for s in samples['samples']}
    lookup = {}
    for row in all_rows:
        key = sample_key(row)
        source = inputs[key]
        if (row['answers'] != source['answers'] or row['effective_tokens'] != len(source['token_ids'])
                or row['stratum'] != source['stratum']):
            raise ValueError(f'Prediction does not match frozen input: {key}')
        lookup[key, row['method']] = float(row['score'])
    for row in new_rows:
        metadata = row['method_metadata']
        router = row['eviction_stats']['router']
        smooth = row['method'] == SMOOTH
        recent = 16 if smooth else 128
        if (metadata['tail_smoothing_width'] != (5 if smooth else 1)
                or bool(metadata['smoothed_selection_calls']) != smooth
                or metadata['recent_tokens'] != recent
                or router['eligible_mid_tokens'] != row['effective_tokens'] - 4 - recent):
            raise ValueError(f'Variant did not apply as configured: {sample_key(row)}')
    tasks = sorted({key[0] for key in inputs})
    scores = {m: {t: np.array([lookup[k, m] for k in inputs if k[0] == t]) for t in tasks}
              for m in methods}
    comparisons = []
    for method, baseline in [(ORIGINAL, SNAP), *((m, b) for m in VARIANTS for b in OLD_METHODS)]:
        deltas = {t: scores[method][t] - scores[baseline][t] for t in tasks}
        rng = np.random.default_rng(2027)
        boot = np.mean([rng.choice(x, (10000, len(x))).mean(axis=1) for x in deltas.values()], axis=0)
        comparisons.append(dict(method=method, reference=baseline,
                                delta=float(np.mean([x.mean() for x in deltas.values()])),
                                ci95=np.quantile(boot, [.025, .975]).tolist(),
                                task_deltas={t: float(x.mean()) for t, x in deltas.items()}))
    result = dict(budget=BUDGET, samples=len(inputs), samples_sha=samples['samples_sha'],
                  macros={m: float(np.mean([v.mean() for v in scores[m].values()])) for m in methods},
                  comparisons=comparisons)
    engine.atomic_write_json(OUT / 'comparison40.json', result)
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('run', 'report'))
    args = parser.parse_args()
    samples = extension.verify_samples()
    protocol, rows = read_run(extension.OUT / 'budget40', OLD_METHODS, samples, BUDGET)
    if args.command == 'run':
        return run(protocol)
    report(samples, protocol, rows)


if __name__ == '__main__':
    raise SystemExit(main())
