"""Screen existing CarveKV variants and confirm a locked policy on separate samples."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

BASE = Path('results/rebuttal_v2')
OUT = BASE / 'budget_tuning'
CORE = BASE / 'inputs48/samples.json'
SMALL = BASE / 'inputs96/samples.json'
HOLDOUT = OUT / 'holdout/samples.json'
SOURCE = Path('experiments/decision_grade/configs/rebuttal_source_samples.json')
BUDGETS = (40, 50, 60, 70, 80)
ORIGINAL = 'effective_support_routed'
SNAP = 'snapkv_mla_smoothed'
FIXED = 'routed_fixed_quota'
POOL = 'v2_pool8'
HARD = 'routed_no_pooling'
CANDIDATES = (ORIGINAL, FIXED, POOL, HARD)
SCREEN = {50: (FIXED, POOL, HARD), 70: (FIXED, POOL, HARD), 80: (POOL, HARD)}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def run_quality(*args):
    subprocess.run([sys.executable, '-m', 'experiments.decision_grade.rebuttal_v2.run_quality',
                    *map(str, args)], check=True)


def quality(budget, samples, directory, methods):
    run_quality('run', '--model-path', '.', '--device', 'cuda:0', '--device-map', 'two_gpu',
                '--split-layer', '14', '--samples-json', samples, '--output-dir', directory,
                '--retained-ratio', budget / 100, '--methods', *methods)


def sample_key(row):
    return row['task'], str(row.get('sample_id', row.get('_id')))


def prepare():
    from ..rebuttal_longbench import check_identity, digest

    core = read(CORE)
    if digest(core['samples']) != core['samples_sha']:
        raise ValueError('Corrupt Core48 cohort')
    excluded = {sample_key(row) for row in core['samples']}
    source = OUT / 'holdout_source.json'
    check_identity(source, {'samples': [row for row in read(SOURCE)['samples']
                                        if sample_key(row) not in excluded],
                            'excluded_core_sha': core['samples_sha']})
    run_quality('prepare', '--model-path', '.', '--output-dir', HOLDOUT.parent,
                '--tasks', *core['identity']['tasks'], '--contexts', *core['identity']['contexts'],
                '--samples-per-task', 12, '--seed', 2028, '--source-samples', source,
                '--longbench-archive', 'LongBench_data.zip')
    verify_holdout()


def verify_holdout():
    from ..rebuttal_longbench import digest

    core, holdout = read(CORE), read(HOLDOUT)
    core_keys = {sample_key(row) for row in core['samples']}
    keys = {sample_key(row) for row in holdout['samples']}
    if (len(keys) != 96 or len(holdout['samples']) != 96 or keys & core_keys
            or digest(holdout['samples']) != holdout['samples_sha']):
        raise ValueError('Invalid confirmation cohort')
    return holdout


def summarize(samples, budget, groups):
    import numpy as np
    from ..rebuttal_longbench import digest, validate_records

    frozen = read(samples)
    ids = {sample_key(row): row for row in frozen['samples']}
    if digest(frozen['samples']) != frozen['samples_sha']:
        raise ValueError('Corrupt comparison cohort')
    allowed_hashes = {frozen['samples_sha']}
    if samples == SMALL:
        core = read(CORE)
        core_rows = {sample_key(row): row for row in core['samples']}
        if (digest(core['samples']) != core['samples_sha']
                or any(core_rows.get(key) != row for key, row in ids.items())):
            raise ValueError('Screening inputs differ from Core48')
        allowed_hashes.add(core['samples_sha'])
    tasks = sorted({task for task, _ in ids})
    lookup, methods, rows = {}, [], []
    protocol = None
    for directory, selected in groups:
        manifest = read(directory / 'manifest.json')
        comparable = {k: v for k, v in manifest.items() if k not in ('methods', 'samples_sha')}
        if (manifest['samples_sha'] not in allowed_hashes or not set(selected) <= set(manifest['methods'])
                or manifest['retained_ratio'] != budget / 100 or manifest['contexts'] != [8192]
                or (protocol is not None and comparable != protocol)):
            raise ValueError(f'Incompatible run protocol: {directory}')
        protocol = comparable
        if not read(directory / 'status.json')['complete']:
            raise ValueError(f'Incomplete run: {directory}')
        methods.extend(selected)
        with (directory / 'predictions.jsonl').open(encoding='utf-8') as stream:
            for line in stream:
                row = json.loads(line)
                key = sample_key(row)
                if key in ids and row['method'] in selected:
                    sample = ids[key]
                    if row['effective_tokens'] != len(sample['token_ids']) or row['answers'] != sample['answers']:
                        raise ValueError(f'Sample mismatch: {key}')
                    rows.append(row)
                    lookup[key, row['method']] = float(row['score'])
    if not validate_records(rows, frozen['samples'], [8192], methods):
        raise ValueError(f'Incomplete {budget}% comparison')
    result = {}
    for method in methods:
        scores = [np.array([lookup[key, method] for key in ids if key[0] == task]) for task in tasks]
        deltas = [arr - np.array([lookup[key, SNAP] for key in ids if key[0] == task])
                  for task, arr in zip(tasks, scores)]
        rng = np.random.default_rng(2027)
        boot = np.mean([rng.choice(arr, (10000, len(arr))).mean(axis=1) for arr in deltas], axis=0)
        result[method] = dict(macro=float(np.mean([arr.mean() for arr in scores])),
                              delta_vs_snap=float(np.mean([arr.mean() for arr in deltas])),
                              ci95=np.quantile(boot, [.025, .975]).tolist(),
                              task_wins_vs_snap=sum(bool(arr.mean() > 0) for arr in deltas))
    return result


def select():
    from ..rebuttal_longbench import check_identity

    decisions, screen = {}, {}
    for budget in BUDGETS:
        reference = BASE / ('core48' if budget == 60 else f'curve{budget}')
        groups = [(reference, (ORIGINAL, SNAP))]
        if budget == 40:
            groups.append((BASE / 'diagnostic40', (FIXED, POOL, HARD)))
        if budget == 80:
            groups.append((BASE / 'routing80', (FIXED,)))
        if budget in SCREEN:
            groups.append((OUT / f'screen{budget}', SCREEN[budget]))
        scores = summarize(SMALL, budget, groups)
        screen[str(budget)] = scores
        best = max(scores[m]['macro'] for m in CANDIDATES if m in scores)
        eligible = [m for m in CANDIDATES if m in scores and scores[m]['macro'] >= best - .25]
        decisions[str(budget)] = ORIGINAL if budget == 60 else max(
            eligible, key=lambda m: scores[m]['task_wins_vs_snap'])
    policy = {'selected': decisions, 'screen': screen, 'screen_sha': read(SMALL)['samples_sha'],
              'confirmation_sha': verify_holdout()['samples_sha'], 'tolerance': .5}
    check_identity(OUT / 'policy.json', policy)
    print(json.dumps(decisions, indent=2))


def confirmation_methods(policy, budget):
    return tuple(dict.fromkeys((SNAP, ORIGINAL, policy['selected'][str(budget)])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=('screen', 'prepare', 'select', 'confirm', 'report'))
    parser.add_argument('--budget', type=int, choices=BUDGETS, action='append')
    args = parser.parse_args()
    if args.task == 'screen':
        for budget in args.budget or SCREEN:
            if budget not in SCREEN:
                parser.error('screen supports 50, 70, and 80 only')
            quality(budget, SMALL, OUT / f'screen{budget}', SCREEN[budget])
    elif args.task == 'prepare':
        prepare()
    elif args.task == 'select':
        select()
    else:
        from ..rebuttal_longbench import check_identity

        policy = read(OUT / 'policy.json')
        if verify_holdout()['samples_sha'] != policy['confirmation_sha']:
            raise ValueError('Confirmation cohort differs from the locked policy')
        if args.task == 'confirm':
            for budget in args.budget or BUDGETS:
                quality(budget, HOLDOUT, OUT / f'confirm{budget}', confirmation_methods(policy, budget))
        else:
            points = {}
            for budget in BUDGETS:
                methods = confirmation_methods(policy, budget)
                points[str(budget)] = summarize(HOLDOUT, budget, [(OUT / f'confirm{budget}', methods)])
            deltas = [points[p][m]['delta_vs_snap'] for p, m in policy['selected'].items()]
            result = {'selected': policy['selected'], 'points': points, 'worst_delta': min(deltas),
                      'leading_budgets': sum(delta > 0 for delta in deltas),
                      'all_within_tolerance': min(deltas) >= -policy['tolerance']}
            check_identity(OUT / 'summary.json', result)
            print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
