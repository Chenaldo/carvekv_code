"""Complete the locked five-budget curve on the existing 40% confirmation cohort."""

import argparse
import json

from .. import rebuttal_longbench as engine
from . import no_pooling_confirm as confirm40
from .budget_followup import COMMITTEE3, read_run
from .budget_tuning import BASE, HARD, ORIGINAL, SNAP, quality, summarize

OUT = BASE / 'no_pooling_curve'
POLICY = {40: HARD, 50: ORIGINAL, 60: COMMITTEE3, 70: ORIGINAL, 80: ORIGINAL}
NEW_BUDGETS = (50, 60, 70, 80)


def protocol_without_budget(manifest):
    return {key: value for key, value in manifest.items() if key != 'retained_ratio'}


def report(samples, reference):
    points = {}
    for budget, method in POLICY.items():
        if budget == 40:
            directory, methods = confirm40.RUN, confirm40.METHODS
        else:
            directory, methods = OUT / f'run{budget}', (method, SNAP)
        manifest, rows = read_run(directory, methods, samples, budget)
        if protocol_without_budget(manifest) != reference:
            raise ValueError(f'Run differs from the 40% evaluation protocol: {directory}')
        vs_snap = summarize(confirm40.SAMPLES, budget, [(directory, methods)])
        task_scores = engine.summarize(rows, samples['samples'], [8192], methods)['table']
        point = vs_snap[method]
        points[str(budget)] = dict(method=method, carvekv=point['macro'], snapkv=vs_snap[SNAP]['macro'],
                                   delta_vs_snap=point['delta_vs_snap'], ci95=point['ci95'],
                                   task_scores=task_scores)
        if budget == 40:
            default = vs_snap[ORIGINAL]
            points[str(budget)]['default_carvekv'] = default
    result = dict(samples=len(samples['samples']), samples_sha=samples['samples_sha'],
                  selected={str(budget): method for budget, method in POLICY.items()},
                  reused_budgets=[40], points=points,
                  positive_point_estimates=sum(p['delta_vs_snap'] > 0 for p in points.values()),
                  positive_95pct_intervals=sum(p['ci95'][0] > 0 for p in points.values()))
    engine.check_identity(OUT / 'summary.json', result)
    print('Retention | CarveKV | Smoothed SnapKV | Difference | Paired 95% CI (unadjusted)')
    for budget, p in points.items():
        low, high = p['ci95']
        print(f"{budget:>3}%      | {p['carvekv']:7.3f} | {p['snapkv']:15.3f} | "
              f"{p['delta_vs_snap']:+10.3f} | [{low:+.3f}, {high:+.3f}]")
    print(json.dumps({key: value for key, value in result.items() if key != 'points'}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('run').add_argument('--budget', type=int, choices=NEW_BUDGETS, action='append')
    commands.add_parser('report')
    args = parser.parse_args()
    samples = confirm40.verify_samples()
    manifest, _ = read_run(confirm40.RUN, confirm40.METHODS, samples, 40)
    if args.command == 'run':
        for budget in dict.fromkeys(args.budget or NEW_BUDGETS):
            quality(budget, confirm40.SAMPLES, OUT / f'run{budget}', (POLICY[budget], SNAP))
    else:
        report(samples, protocol_without_budget(manifest))


if __name__ == '__main__':
    main()
