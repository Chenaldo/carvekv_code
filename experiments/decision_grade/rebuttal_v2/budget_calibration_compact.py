"""Screen three targeted variants and confirm five budgets within a smaller run."""

import argparse
import json

from ..datasets import load_longbench_records, stratified_longbench_sample
from ..rebuttal_longbench import check_identity, digest
from . import budget_extension as extension
from .budget_calibration import FRESH as PREVIOUS_CALIBRATION
from .budget_calibration import excluded_keys as previously_used_keys
from .budget_tuning import BASE, BUDGETS, FIXED, ORIGINAL, POOL, SNAP
from .budget_tuning import quality, read, run_quality, sample_key, summarize

OUT = BASE / 'budget_calibration_compact'
FRESH = OUT / 'fresh/samples.json'
FRESH_SOURCE = OUT / 'fresh_source.json'
POLICY = OUT / 'policy.json'
CANDIDATES = {40: (POOL, FIXED), 60: ('v2_committee3',)}
MIN_GAIN = 0.25
PER_TASK = 20
SEED = 2032


def excluded_keys():
    excluded = previously_used_keys()
    if PREVIOUS_CALIBRATION.exists():
        excluded.update(sample_key(row) for row in read(PREVIOUS_CALIBRATION)['samples'])
    return excluded


def prepare_fresh(archive, tasks):
    excluded = excluded_keys()
    rows = []
    for index, task in enumerate(tasks):
        eligible = [row for row in load_longbench_records(task, archive_path=archive)
                    if (task, str(row['_id'])) not in excluded]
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
    if (len(rows) != 160 or len(actual) != 160 or actual != expected
            or excluded_keys() & actual.keys() or frozen['samples_sha'] != digest(rows)
            or frozen['identity']['contexts'] != [8192]):
        raise ValueError('Invalid compact validation cohort')
    return frozen


def lock(archive):
    screening = extension.verify_samples()
    selected, scores = {}, {}
    for budget in BUDGETS:
        candidates = CANDIDATES.get(budget, ())
        groups = [(extension.OUT / f'budget{budget}', (ORIGINAL, SNAP))]
        if candidates:
            groups.append((OUT / f'screen{budget}', candidates))
        point = summarize(extension.SAMPLES, budget, groups)
        best = max((ORIGINAL, *candidates), key=lambda method: point[method]['macro'])
        gain = point[best]['macro'] - point[ORIGINAL]['macro']
        selected[str(budget)] = best if gain >= MIN_GAIN else ORIGINAL
        scores[str(budget)] = point
    fresh = prepare_fresh(archive, screening['identity']['tasks'])
    policy = dict(selected=selected, screening_scores=scores, minimum_screen_gain=MIN_GAIN,
                  screening_sha=screening['samples_sha'], fresh_sha=fresh['samples_sha'])
    check_identity(POLICY, policy)
    print(json.dumps(selected, indent=2))


def report(policy, fresh):
    points = {}
    reference = None
    for budget in BUDGETS:
        method = policy['selected'][str(budget)]
        directory = OUT / f'confirm{budget}'
        manifest = read(directory / 'manifest.json')
        protocol = {k: v for k, v in manifest.items() if k not in ('methods', 'retained_ratio')}
        if manifest['methods'] != [method, SNAP] or (reference is not None and protocol != reference):
            raise ValueError(f'Unexpected confirmation protocol: {directory}')
        reference = protocol
        points[str(budget)] = summarize(FRESH, budget, [(directory, (method, SNAP))])
    chosen = [points[budget][method] for budget, method in policy['selected'].items()]
    result = dict(samples=len(fresh['samples']), samples_sha=fresh['samples_sha'],
                  selected=policy['selected'], points=points,
                  positive_point_estimates=sum(point['delta_vs_snap'] > 0 for point in chosen),
                  positive_95pct_intervals=sum(point['ci95'][0] > 0 for point in chosen))
    check_identity(OUT / 'summary.json', result)
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('screen').add_argument('--budget', type=int, choices=CANDIDATES, action='append')
    commands.add_parser('confirm').add_argument('--budget', type=int, choices=BUDGETS, action='append')
    commands.add_parser('lock').add_argument('--archive', default='LongBench_data.zip')
    commands.add_parser('report')
    args = parser.parse_args()
    if args.command == 'screen':
        extension.verify_samples()
        for budget in dict.fromkeys(args.budget or CANDIDATES):
            quality(budget, extension.SAMPLES, OUT / f'screen{budget}', CANDIDATES[budget])
    elif args.command == 'lock':
        lock(args.archive)
    else:
        policy, fresh = read(POLICY), verify_fresh()
        if fresh['samples_sha'] != policy['fresh_sha']:
            raise ValueError('Fresh cohort differs from the locked policy')
        if args.command == 'report':
            report(policy, fresh)
        else:
            for budget in dict.fromkeys(args.budget or BUDGETS):
                methods = (policy['selected'][str(budget)], SNAP)
                quality(budget, FRESH, OUT / f'confirm{budget}', methods)


if __name__ == '__main__':
    main()
