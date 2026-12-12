"""Confirm the no-pooling variant at 40% retention on a fresh LongBench cohort."""

import argparse
from collections import Counter
import json

from .. import rebuttal_longbench as engine
from ..datasets import load_longbench_records, stratified_longbench_sample
from . import budget_calibration_compact as compact
from .budget_followup import read_run
from .budget_tuning import BASE, HARD, ORIGINAL, SNAP, quality, read, run_quality, sample_key, summarize

OUT = BASE / 'no_pooling_confirm'
SOURCE = OUT / 'source.json'
SAMPLES = OUT / 'inputs/samples.json'
RUN = OUT / 'run40'
METHODS = (ORIGINAL, HARD, SNAP)
BUDGET = 40
PER_TASK = 20
SEED = 2033


def excluded_keys():
    return compact.excluded_keys() | {sample_key(row) for row in read(compact.FRESH)['samples']}


def prepare(archive):
    excluded = excluded_keys()
    rows = []
    for index, task in enumerate(engine.TASKS):
        eligible = [row for row in load_longbench_records(task, archive_path=archive)
                    if (task, str(row['_id'])) not in excluded]
        _, strata = stratified_longbench_sample(eligible, count=PER_TASK, seed=SEED + 10007 * index)
        rows.extend(dict(task=task, _id=row['_id'], stratum=row['stratum']) for row in strata)
    engine.check_identity(SOURCE, {'samples': rows})
    run_quality('prepare', '--model-path', '.', '--output-dir', SAMPLES.parent,
                '--tasks', *engine.TASKS, '--contexts', 8192, '--samples-per-task', PER_TASK,
                '--seed', SEED, '--source-samples', SOURCE, '--longbench-archive', archive)
    verify_samples()


def verify_samples():
    frozen = read(SAMPLES)
    rows = frozen['samples']
    actual = {sample_key(row): row['stratum'] for row in rows}
    expected = {sample_key(row): row['stratum'] for row in read(SOURCE)['samples']}
    counts = Counter((row['task'], row['stratum']) for row in rows)
    balanced = {(task, stratum): PER_TASK // 4 for task in engine.TASKS for stratum in range(4)}
    if (len(actual) != len(rows) or actual != expected or counts != balanced
            or excluded_keys() & actual.keys() or frozen['samples_sha'] != engine.digest(rows)
            or frozen['identity']['contexts'] != [8192]):
        raise ValueError('Invalid confirmation cohort')
    return frozen


def report(samples):
    _, rows = read_run(RUN, METHODS, samples, BUDGET)
    vs_snap = summarize(SAMPLES, BUDGET, [(RUN, METHODS)])
    result = engine.summarize(rows, samples['samples'], [8192], METHODS, bootstrap_samples=10000)
    no_pool_gain = next(row for row in result['paired_deltas'] if row['method'] == HARD)
    comparisons = [dict(method=HARD, reference=ORIGINAL,
                        delta=no_pool_gain['delta_vs_routed'], ci95=no_pool_gain['ci95'])]
    comparisons.extend(dict(method=method, reference=SNAP, delta=vs_snap[method]['delta_vs_snap'],
                            ci95=vs_snap[method]['ci95']) for method in (HARD, ORIGINAL))
    summary = dict(budget=BUDGET, samples=len(samples['samples']), samples_sha=samples['samples_sha'],
                   macros={method: vs_snap[method]['macro'] for method in METHODS},
                   comparisons=comparisons, scores=result['table'])
    engine.check_identity(OUT / 'summary.json', summary)
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('prepare').add_argument('--archive', default='LongBench_data.zip')
    commands.add_parser('run')
    commands.add_parser('report')
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args.archive)
    elif args.command == 'run':
        verify_samples()
        quality(BUDGET, SAMPLES, RUN, METHODS)
    else:
        report(verify_samples())


if __name__ == '__main__':
    main()
