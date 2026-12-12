"""Calibrate a CarveKV configuration per budget and evaluate it on fresh inputs."""

import argparse
import json

from ..datasets import load_longbench_records, stratified_longbench_sample
from ..rebuttal_longbench import check_identity, digest
from . import budget_extension as extension
from .budget_tuning import BASE, BUDGETS, FIXED, HARD, ORIGINAL, POOL, SNAP, SOURCE
from .budget_tuning import quality, read, run_quality, sample_key, summarize

OUT = BASE / 'budget_calibration'
FRESH_SOURCE = OUT / 'fresh_source.json'
FRESH = OUT / 'fresh/samples.json'
POLICY = OUT / 'policy.json'
CANDIDATES = {40: (POOL, FIXED), 50: (POOL, FIXED), 60: (POOL, FIXED),
              70: (POOL,), 80: (HARD,)}
MIN_GAIN = 0.25
PER_TASK = 40
SEED = 2031
PREVIOUS_LONG_CONTEXT = (BASE / 'code_long/samples.json', BASE / 'natural16/samples.json')


def screen_dir(budget):
    return OUT / f'screen{budget}'


def screen_scores(budget):
    return summarize(extension.SAMPLES, budget, [
        (extension.OUT / f'budget{budget}', (ORIGINAL, SNAP)),
        (screen_dir(budget), CANDIDATES[budget]),
    ])


def excluded_keys():
    return {sample_key(row) for path in (SOURCE, *PREVIOUS_LONG_CONTEXT) for row in read(path)['samples']}


def prepare_fresh(archive, tasks):
    excluded = excluded_keys()
    rows = []
    for index, task in enumerate(tasks):
        records = load_longbench_records(task, archive_path=archive)
        eligible = [row for row in records if (task, str(row['_id'])) not in excluded]
        _, strata = stratified_longbench_sample(eligible, count=PER_TASK, seed=SEED + 10007 * index)
        rows.extend(dict(task=task, _id=row['_id'], stratum=row['stratum']) for row in strata)
    check_identity(FRESH_SOURCE, {'samples': rows})
    run_quality('prepare', '--model-path', '.', '--output-dir', FRESH.parent,
                '--tasks', *tasks, '--contexts', 8192, '--samples-per-task', PER_TASK,
                '--seed', SEED, '--source-samples', FRESH_SOURCE, '--longbench-archive', archive)
    return verify_fresh()


def verify_fresh():
    frozen = read(FRESH)
    rows = frozen['samples']
    actual = {sample_key(row): row['stratum'] for row in rows}
    expected = {sample_key(row): row['stratum'] for row in read(FRESH_SOURCE)['samples']}
    excluded = excluded_keys()
    if (len(rows) != 320 or len(actual) != 320 or actual != expected or excluded & actual.keys()
            or frozen['samples_sha'] != digest(rows) or frozen['identity']['contexts'] != [8192]):
        raise ValueError('Invalid fresh validation inputs')
    return frozen


def lock(archive, screening):
    scores = {str(budget): screen_scores(budget) for budget in BUDGETS}
    selected = {}
    for budget, methods in CANDIDATES.items():
        point = scores[str(budget)]
        best = max(methods, key=lambda method: point[method]['macro'])
        gain = point[best]['macro'] - point[ORIGINAL]['macro']
        selected[str(budget)] = best if gain >= MIN_GAIN else ORIGINAL
    fresh = prepare_fresh(archive, screening['identity']['tasks'])
    policy = dict(selected=selected, candidates={str(k): list(v) for k, v in CANDIDATES.items()},
                  minimum_screen_gain=MIN_GAIN, screening_sha=screening['samples_sha'],
                  screening_scores=scores, fresh_sha=fresh['samples_sha'])
    check_identity(POLICY, policy)
    print(json.dumps(selected, indent=2))


def methods_for(policy, budget):
    return tuple(dict.fromkeys((ORIGINAL, SNAP, policy['selected'][str(budget)])))


def report(policy, fresh):
    points = {}
    reference = None
    for budget in BUDGETS:
        directory = OUT / f'confirm{budget}'
        methods = methods_for(policy, budget)
        manifest = read(directory / 'manifest.json')
        protocol = {k: v for k, v in manifest.items() if k not in ('methods', 'retained_ratio')}
        if manifest['methods'] != list(methods) or (reference is not None and protocol != reference):
            raise ValueError(f'Unexpected confirmation protocol: {directory}')
        reference = protocol
        points[str(budget)] = summarize(FRESH, budget, [(directory, methods)])
    chosen = [points[budget][method] for budget, method in policy['selected'].items()]
    result = dict(samples=len(fresh['samples']), samples_sha=fresh['samples_sha'],
                  selected=policy['selected'], points=points,
                  positive_point_estimates=sum(p['delta_vs_snap'] > 0 for p in chosen),
                  positive_95pct_intervals=sum(p['ci95'][0] > 0 for p in chosen))
    check_identity(OUT / 'summary.json', result)
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('screen', 'confirm'):
        commands.add_parser(name).add_argument('--budget', type=int, choices=BUDGETS, action='append')
    commands.add_parser('lock').add_argument('--archive', default='LongBench_data.zip')
    commands.add_parser('report')
    args = parser.parse_args()
    if args.command in ('screen', 'lock'):
        screening = extension.verify_samples()
        if args.command == 'lock':
            lock(args.archive, screening)
        else:
            for budget in dict.fromkeys(args.budget or BUDGETS):
                quality(budget, extension.SAMPLES, screen_dir(budget), CANDIDATES[budget])
        return
    policy, fresh = read(POLICY), verify_fresh()
    if fresh['samples_sha'] != policy['fresh_sha']:
        raise ValueError('Fresh cohort differs from the locked policy')
    if args.command == 'report':
        report(policy, fresh)
    else:
        for budget in dict.fromkeys(args.budget or BUDGETS):
            quality(budget, FRESH, OUT / f'confirm{budget}', methods_for(policy, budget))


if __name__ == '__main__':
    main()
