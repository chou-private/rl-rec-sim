"""Predeclared paired-seed contrasts; do not treat episodes as independent seeds."""
import argparse
import csv
import numpy as np
from experiments.yahoo_habits.data import save
from experiments.yahoo_habits.report import seed_summary
from .design import PAIRS, NEW_ARMS
from .run import read


def report(root):
    results = read(root / 'results.json')
    aggregate = seed_summary(results)
    save(root / 'summary.json', aggregate)
    with (root / 'summary.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['policy_environment', 'metric', 'mean', 'seed_sd', 'n_seeds'])
        for key, metrics in aggregate.items():
            for name, value in metrics.items():
                w.writerow([key, name, value['mean'], value['sd'], value['n_seeds']])
    diffs = {}
    for seed, values in results.items():
        diffs[seed] = {}
        for left, right, env in PAIRS:
            a, b = left + '_in_' + env, right + '_in_' + env
            diffs[seed][a + '_minus_' + b] = {
                k: (np.asarray(v) - np.asarray(values[b][k])).tolist()
                for k, v in values[a].items()
                if v is not None and values[b].get(k) is not None and k not in ('users', 'episodes')}
    save(root / 'paired_seed_differences.json', dict(per_seed=diffs, summary=seed_summary(diffs)))
    training = {}
    for seed in results:
        training[seed] = {}
        for arm in NEW_ARMS:
            hist = read(root / f'seed_{seed}/{arm}/history.json')
            config = read(root / 'config.json')['args']
            training[seed][arm] = dict(
                steps=hist[-1]['steps'], updates=hist[-1]['updates'],
                nonzero_reward_samples=int(round(sum(h['train_feedback_rate'] * config['steps'] for h in hist))),
                selected_epoch=read(root / f'seed_{seed}/{arm}/selection.json')['epoch'],
                last_validation_return=hist[-1]['validation']['mean_discounted_return'])
    save(root / 'training_diagnostics.json', training)
    (root / 'interpretation.txt').write_text(
        'Primary: same-environment discounted observed return. Secondary: first-step and trajectory feedback/rating/risk, '
        'group summaries, fixed-history probes, and positive reward counts.\n'
        'Cross-environment evaluation retains training input coordinates. Calibration density matching is uniform-user/catalog, '
        'not a guarantee of equal on-policy feedback rates. Seeds share users.\n'
        'alpha=4 is a sensitivity assumption, not identified exposure correction. A null own-shuffle contrast does not prove '
        'group information is useless. More feedback also changes observations and optimization, not only reward sparsity.\n')


if __name__ == '__main__':
    from pathlib import Path
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    report(p.parse_args().root)
