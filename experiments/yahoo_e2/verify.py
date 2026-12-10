"""Audit transformations and every archived trajectory without requiring model weights."""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
from experiments.yahoo_habits.data import save, donors
from experiments.yahoo_habits.rl import profile_inputs
from experiments.yahoo_habits.probes import summarize_pairs
from .design import ARMS, NEW_ARMS, DESTINATIONS, standardized
from .run import read, extra_summary


def compare(actual, expected, label):
    if isinstance(expected, dict):
        assert set(actual) == set(expected), label
        for k, v in expected.items():
            compare(actual[k], v, label + '/' + k)
    elif isinstance(expected, str):
        assert actual == expected, label
    elif expected is None:
        assert actual is None, label
    else:
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-8, err_msg=label)


def verify(root):
    config = read(root / 'config.json'); args = config['args']
    pools = read(root / 'pools.json'); evaluated = read(root / 'evaluated_pools.json')
    donor = read(root / 'donors.json'); ids = np.array(donor['user_ids']); lookup = {u: i for i, u in enumerate(ids)}
    ix = {k: np.array([lookup[u] for u in v]) for k, v in pools.items()}
    mapping = donors(ix, len(ids), args['shuffle_seed'])
    assert donor['donor_user_ids'] == ids[mapping].tolist()
    assert sorted(np.concatenate(list(ix.values())).tolist()) == list(range(len(ids)))
    groups = np.load(root / 'groups.npy', allow_pickle=False)
    counts = Counter()
    for seed in args['seeds']:
        out = root / f'seed_{seed}'
        audit = read(out / 'design.json')
        with np.load(out / 'feedback_and_inputs.npz', allow_pickle=False) as saved:
            t = {k: saved[k].copy() for k in saved.files}
        np.testing.assert_array_equal(t['user_ids'], ids)
        assert all(np.isfinite(t[e]).all() and t[e].min() >= 0 and t[e].max() <= 1 for e in DESTINATIONS)
        assert t['E2_scaled'].max() < 1 and t['E2_scaled'].min() > 0
        np.testing.assert_allclose(t['E2_scaled'], args['alpha'] * t['E2'], rtol=0, atol=1e-12)
        c = audit['matched_coefficient']
        np.testing.assert_allclose(t['E1_matched'], c * t['E1'], rtol=0, atol=1e-12)
        cal = ix['calibration']; marginal = t['calibration_rating_marginal']
        assert marginal.shape == (len(cal), 5)
        np.testing.assert_allclose(marginal.sum(1), 1, atol=1e-6)
        rates = {e: float(np.mean(np.sum(marginal * t[e][cal], axis=1))) for e in ('E0', *DESTINATIONS)}
        compare(audit['calibration_reference'], rates, 'reference rates')
        np.testing.assert_allclose(rates['E1_matched'], rates['E2_scaled'], rtol=0, atol=1e-12)
        z, zaudit = standardized(t['E2'], cal)
        compare(audit['standardization'], zaudit, 'standardization')
        old_inputs, _ = profile_inputs(t, ix, args['shuffle_seed'])
        for arm, (env, mode) in ARMS.items():
            if arm in old_inputs:
                expected = old_inputs[arm]
            elif mode == 'zero':
                expected = np.zeros_like(z)
            else:
                source = z if mode.startswith('standardized') else t[env]
                expected = source[mapping if mode.endswith('shuffle') else np.arange(len(ids))].astype(np.float32)
            np.testing.assert_array_equal(t[arm], expected)
        initial = []
        for arm in NEW_ARMS:
            hist = read(out / arm / 'history.json'); sel = read(out / arm / 'selection.json')
            assert len(hist) == args['epochs']
            for epoch, h in enumerate(hist, 1):
                assert h['epoch'] == epoch and h['steps'] == epoch * args['steps']
                assert 0 <= h['train_feedback_rate'] <= 1
            best = max(h['validation']['mean_discounted_return'] for h in hist)
            assert sel['validation_discounted_return'] == best
            assert sel['epoch'] == next(h['epoch'] for h in hist if h['validation']['mean_discounted_return'] == best)
            assert hist[-1]['updates'] > 0
            initial.append(sel['initial_sha256']); counts['trained_policies'] += 1
        reused = read(out / 'reused_policies.json')
        original_initial = [v['selection']['initial_sha256'] for v in reused.values()]
        assert len(set(initial + original_initial)) == 1
        results = read(out / 'results.json'); grouped = read(out / 'group_results.json')
        expected_keys = {a + '_in_' + e for a in (*ARMS, 'random', 'greedy_rating', 'greedy_feedback') for e in DESTINATIONS}
        assert set(results) == set(grouped) == expected_keys
        for key in sorted(expected_keys):
            env = key.split('_in_')[1]; table = t[env]
            rows = read(out / (key + '_test.json')); seen = Counter()
            for r in rows:
                seen[(r['user_id'], r['replicate'])] += 1
                steps = r['steps']
                assert 1 <= steps <= args['horizon']
                assert len(r['actions']) == len(set(r['actions'])) == len(r['ratings']) == len(r['flags']) == steps
                assert all(0 <= a < 1000 for a in r['actions'])
                streak = 0; reward = 0; discounted = 0
                for step, (star, flag) in enumerate(zip(r['ratings'], r['flags'])):
                    assert 1 <= star <= 5 and flag in (0, 1)
                    prob = table[lookup[r['user_id']], star - 1]
                    assert prob > 0 or flag == 0
                    assert prob < 1 or flag == 1
                    streak = streak + 1 if star <= args['tau'] else 0
                    assert step == steps - 1 or streak < args['k']
                    reward += star * flag; discounted += args['gamma'] ** step * star * flag
                assert r['low_exit'] == int(streak >= args['k'])
                assert r['silent_exit'] == int(streak >= args['k'] and not any(r['flags'][-args['k']:]))
                assert r['low_exit'] or steps == args['horizon']
                assert r['reward'] == reward and r['true_total'] == sum(r['ratings']) and r['feedback'] == sum(r['flags'])
                assert np.isclose(r['discounted_return'], discounted, atol=1e-8)
                for field in ('expected_feedback', 'reference_feedback', 'expected_rating', 'low_risk'):
                    assert len(r[field]) == steps and np.isfinite(r[field]).all()
                counts['episodes'] += 1; counts['steps'] += steps
            assert set(seen) == {(u, j) for u in evaluated['test'] for j in range(args['eval_repeats'])}
            assert set(seen.values()) == {1}
            actual, actual_groups = extra_summary(rows, 1000, ids, groups)
            compare(results[key], actual, key)
            compare(grouped[key], actual_groups, key + '/groups')
            counts['evaluation_files'] += 1
        for arm in ARMS:
            probe = read(out / (arm + '_paired_probes.json'))
            contexts = probe['contexts']
            subsets = {
                'profile_own_to_donor': [r for r in contexts if r['kind'] == 'profile_own_to_donor'],
                'profile_own_to_donor_changed': [r for r in contexts if r['kind'] == 'profile_own_to_donor' and not r['identical_profiles']],
                'rating_hidden_to_shown_supported': [r for r in contexts if r['kind'] == 'rating_hidden_to_shown' and r['both_observations_supported']],
            }
            for name, subset in subsets.items():
                compare(probe['summary'][name], summarize_pairs(subset), arm + '/' + name)
    assert read(root / 'source_preservation.json')['status'] == 'passed'
    result = dict(status='passed', **counts)
    save(root / 'verification.json', result)
    print(result, flush=True)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    verify(p.parse_args().root)
