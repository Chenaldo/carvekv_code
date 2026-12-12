"""Evaluate fixed CarveKV and smoothed SnapKV on the remaining LongBench samples."""

import argparse
from collections import Counter
import json

from ..rebuttal_longbench import check_identity, digest
from .budget_tuning import (
    BASE, BUDGETS, CORE, ORIGINAL, SNAP, SOURCE, quality, read, run_quality,
    sample_key, summarize, verify_holdout,
)

OUT = BASE / 'budget_extension'
SOURCE_REMAINDER = OUT / 'source_remainder.json'
SAMPLES = OUT / 'inputs/samples.json'
METHODS = (ORIGINAL, SNAP)
SEED = 2029
PER_TASK = 40


def prepare(archive):
    core, holdout = read(CORE), verify_holdout()
    core_keys = {sample_key(row) for row in core['samples']}
    if len(core['samples']) != 384 or len(core_keys) != 384 or core['samples_sha'] != digest(core['samples']):
        raise ValueError('Invalid Core48 cohort')
    excluded = core_keys | {sample_key(row) for row in holdout['samples']}
    source = read(SOURCE)['samples']
    source_keys = {sample_key(row) for row in source}
    if len(source) != len(source_keys) or not excluded <= source_keys:
        raise ValueError('Source pool does not match the previous cohorts')
    remaining = [row for row in source if sample_key(row) not in excluded]
    tasks = core['identity']['tasks']
    expected = {(task, stratum): PER_TASK // 4 for task in tasks for stratum in range(4)}
    counts = Counter((row['task'], row['stratum']) for row in remaining)
    if len(tasks) != 8 or counts != expected or core['identity']['contexts'] != [8192]:
        raise ValueError(f'Unexpected remainder or Core48 protocol: {counts}')
    check_identity(SOURCE_REMAINDER, dict(samples=remaining, excluded_core_sha=core['samples_sha'],
                                          excluded_holdout_sha=holdout['samples_sha']))
    run_quality('prepare', '--model-path', '.', '--output-dir', SAMPLES.parent,
                '--tasks', *tasks, '--contexts', 8192, '--samples-per-task', PER_TASK,
                '--seed', SEED, '--source-samples', SOURCE_REMAINDER, '--longbench-archive', archive)
    verify_samples()


def verify_samples():
    frozen = read(SAMPLES)
    rows = frozen['samples']
    expected = {sample_key(row): row['stratum'] for row in read(SOURCE_REMAINDER)['samples']}
    actual = {sample_key(row): row['stratum'] for row in rows}
    if (len(rows) != 320 or len(actual) != 320 or actual != expected
            or frozen['samples_sha'] != digest(rows) or frozen['identity']['contexts'] != [8192]):
        raise ValueError('Frozen extension inputs differ from the locked remainder')
    return frozen


def report(frozen):
    points = {}
    reference = None
    for budget in BUDGETS:
        directory = OUT / f'budget{budget}'
        manifest = read(directory / 'manifest.json')
        protocol = {key: value for key, value in manifest.items() if key != 'retained_ratio'}
        if manifest['methods'] != list(METHODS) or (reference is not None and protocol != reference):
            raise ValueError(f'Unexpected comparison protocol: {directory}')
        reference = protocol
        scores = summarize(SAMPLES, budget, [(directory, METHODS)])
        points[str(budget)] = scores
    result = dict(samples=len(frozen['samples']), samples_sha=frozen['samples_sha'], points=points,
                  positive_point_estimates=sum(p[ORIGINAL]['delta_vs_snap'] > 0 for p in points.values()),
                  positive_95pct_intervals=sum(p[ORIGINAL]['ci95'][0] > 0 for p in points.values()))
    check_identity(OUT / 'summary.json', result)
    print('Retention | CarveKV | Smoothed SnapKV | Difference | Paired 95% CI (unadjusted)')
    for budget, scores in points.items():
        carve, snap = scores[ORIGINAL], scores[SNAP]
        low, high = carve['ci95']
        print(f"{budget:>3}%      | {carve['macro']:7.3f} | {snap['macro']:15.3f} | "
              f"{carve['delta_vs_snap']:+10.3f} | [{low:+.3f}, {high:+.3f}]")
    print(json.dumps({key: value for key, value in result.items() if key != 'points'}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('prepare').add_argument('--archive', default='LongBench_data.zip')
    commands.add_parser('run').add_argument('--budget', type=int, choices=BUDGETS, action='append')
    commands.add_parser('report')
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args.archive)
        return
    frozen = verify_samples()
    if args.command == 'run':
        for budget in dict.fromkeys(args.budget or BUDGETS):
            quality(budget, SAMPLES, OUT / f'budget{budget}', METHODS)
    else:
        report(frozen)


if __name__ == '__main__':
    main()
