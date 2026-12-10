"""Read-only reuse of R0-R6; train R7-R12 in a new directory."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from experiments.yahoo_downstream.core import QNetwork, digest
from experiments.yahoo_selective.run import load_b
from experiments.yahoo_habits.data import load_data, save
from experiments.yahoo_habits.rl import (ARMS as OLD_ARMS, build_tables, profile_inputs,
    train, evaluate, action_metrics, summary, preflight, HabitSession, select_action)
from experiments.yahoo_habits.probes import action_pair, visibility_states, summarize_pairs
from .design import ARMS, NEW_ARMS, DESTINATIONS, build_design


def read(path):
    return json.loads(Path(path).read_text())


def checkpoint(path, device, state_dim, n_items, hidden):
    cp = torch.load(path, map_location=device, weights_only=True)
    if (cp['state_dim'], cp['n_items'], cp['hidden']) != (state_dim, n_items, hidden):
        raise ValueError(f'Checkpoint dimensions differ: {path}')
    policy = QNetwork(state_dim, n_items, hidden).to(device)
    policy.load_state_dict(cp['state_dict'])
    if any(not torch.isfinite(v).all() for v in policy.state_dict().values()):
        raise ValueError(f'Nonfinite checkpoint: {path}')
    return policy.eval()


def source_manifest(root, seeds):
    paths = [root / n for n in ('config.json', 'pools.json', 'evaluated_pools.json',
        'donors.json', 'feedback_and_inputs.npz', 'section23.json')]
    for seed in seeds:
        out = root / f'seed_{seed}'
        paths += [out / 'model_audit.json', out / 'results.json']
        for arm in OLD_ARMS:
            paths += [out / arm / n for n in ('best.pt', 'selection.json', 'history.json')]
    for p in paths:
        if not p.is_file():
            raise ValueError(f'Missing original artifact: {p}. Use the server run with best.pt files, not the weight-excluded archive.')
    return {str(p.relative_to(root)): digest(p) for p in paths}


def validate_base(base, data, tables, inputs, mapping, args):
    if read(base / 'pools.json') != {k: data['ids'][v].tolist() for k, v in data['pools'].items()}:
        raise ValueError('Original experiment splits differ')
    with np.load(base / 'feedback_and_inputs.npz', allow_pickle=False) as old:
        np.testing.assert_array_equal(old['user_ids'], data['ids'])
        for k, v in {**tables, **inputs}.items():
            np.testing.assert_allclose(old[k], v, rtol=0, atol=1e-7, err_msg=k)
    donors = read(base / 'donors.json')
    if donors['user_ids'] != data['ids'].tolist() or donors['donor_user_ids'] != data['ids'][mapping].tolist():
        raise ValueError('Original donor mapping differs')
    pools = {k: v[:args.smoke_users] for k, v in data['pools'].items()} if args.smoke else data['pools']
    if read(base / 'evaluated_pools.json') != {k: data['ids'][v].tolist() for k, v in pools.items()}:
        raise ValueError('Original evaluated users differ')
    return pools


def validate_model_audit(original, current):
    # Prefixes can differ between server/local filesystem; identities cannot.
    normalize = lambda d: {Path(k).name: v for k, v in d.items()}
    if len(normalize(original)) != len(original) or normalize(original) != normalize(current):
        raise ValueError('Frozen B checkpoint/mapping/splits hashes differ from original experiment')


def extra_summary(rows, n_items, ids, groups):
    result = summary(rows, n_items)
    for name in ('expected_feedback', 'expected_rating', 'low_risk'):
        result['first_' + name] = float(np.mean([r[name][0] for r in rows]))
    result['first_feedback_advantage'] = float(np.mean([r['expected_feedback'][0] - r['reference_feedback'][0] for r in rows]))
    result['no_feedback_episode_rate'] = float(np.mean([r['feedback'] == 0 for r in rows]))
    lookup = dict(zip(ids.tolist(), groups.tolist()))
    grouped = {str(g): summary([r for r in rows if lookup[r['user_id']] == g], n_items)
               for g in range(5) if any(lookup[r['user_id']] == g for r in rows)}
    return result, grouped


@torch.no_grad()
def probes(policy, arm, users, data, p, tables, emb, inputs, mapping, args, seed):
    env_name, mode = ARMS[arm]
    table = tables[env_name]
    metrics = action_metrics(p, table, args.tau)
    rows = []
    for user in users:
        env = HabitSession(p, table, emb, user, np.random.default_rng([seed, 3, int(data['ids'][user])]), inputs[arm], args, metrics)
        for step in range(args.probe_steps):
            factual = env.state()
            if mode in ('own', 'standardized_own'):
                changed = factual.copy()
                changed[-5:] = inputs[arm][mapping[user]]
                rows.append(dict(user_id=int(data['ids'][user]), step=step, kind='profile_own_to_donor',
                    identical_profiles=bool(np.array_equal(factual[-5:], changed[-5:])),
                    **action_pair(policy, factual, changed, env.mask(), user, metrics, args.device)))
            action = select_action(policy, factual, env.mask(), args.device)
            env.step(action)
            if env.done:
                break
            hidden, shown = visibility_states(env.state(), env.ratings[-1])
            probability = float(table[user, env.ratings[-1] - 1])
            rows.append(dict(user_id=int(data['ids'][user]), step=step + 1, kind='rating_hidden_to_shown',
                both_observations_supported=bool(0 < probability < 1),
                **action_pair(policy, hidden, shown, env.mask(), user, metrics, args.device)))
    selections = {
        'profile_own_to_donor': [r for r in rows if r['kind'] == 'profile_own_to_donor'],
        'profile_own_to_donor_changed': [r for r in rows if r['kind'] == 'profile_own_to_donor' and not r['identical_profiles']],
        'rating_hidden_to_shown_supported': [r for r in rows if r['kind'] == 'rating_hidden_to_shown' and r['both_observations_supported']],
    }
    return dict(summary={k: summarize_pairs(v) for k, v in selections.items()}, contexts=rows,
        interpretation='Fixed factual user/history/mask; user-averaged sensitivity, not causal active information seeking')


def run(args):
    torch.set_num_threads(args.threads)
    base = args.base_root.resolve()
    output = args.output.resolve()
    if output == base or base in output.parents or output in base.parents:
        raise ValueError('Output must be separate from original experiment directory')
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite: {output}')
    manifest = source_manifest(base, args.seeds)
    data = load_data(args.raw, args.em_root, args.smoke)
    base_tables, section = build_tables(data)
    if not np.isfinite(args.alpha) or args.alpha <= 0 or (args.alpha * base_tables['E2']).max() >= 1:
        raise ValueError('Scaled probabilities must remain below 1; clipping is forbidden')
    base_inputs, mapping = profile_inputs(base_tables, data['pools'], args.shuffle_seed)
    pools = validate_base(base, data, base_tables, base_inputs, mapping, args)
    # Validate every requested original B identity before starting any training.
    for seed in args.seeds:
        current = {str(p): digest(p) for p in (args.em_root / f'seed_{seed}/B/best.pt',
                   args.em_root / 'original_user_ids.npy', args.em_root / 'splits.json')}
        validate_model_audit(read(base / f'seed_{seed}/model_audit.json'), current)
    output.mkdir(parents=True, exist_ok=False)
    source_paths = [*Path(__file__).parent.glob('*.py'), *Path('experiments/yahoo_habits').glob('*.py'),
        Path('experiments/yahoo_selective/run.py'), Path('experiments/yahoo_selective/environment.py'),
        Path('experiments/yahoo_downstream/core.py'), Path('experiments/yahoo_em/data.py')]
    save(output / 'config.json', dict(args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        arms=ARMS, new_arms=list(NEW_ARMS), destinations=DESTINATIONS, data_audit=data['audit'],
        source_hashes={str(p): digest(p) for p in source_paths}, torch=torch.__version__, numpy=np.__version__))
    save(output / 'source_manifest.json', manifest)
    save(output / 'section23.json', section)
    for name, selected in [('pools', data['pools']), ('evaluated_pools', pools)]:
        save(output / (name + '.json'), {k: data['ids'][v].tolist() for k, v in selected.items()})
    save(output / 'donors.json', dict(user_ids=data['ids'].tolist(), donor_user_ids=data['ids'][mapping].tolist()))
    np.save(output / 'groups.npy', data['groups'])
    all_results = {}
    for seed in args.seeds:
        out = output / f'seed_{seed}'
        out.mkdir()
        ids, bpools, p, emb, model_audit = load_b(args.em_root, seed, args.device)
        if not np.array_equal(ids, data['ids']) or any(not np.array_equal(bpools[k], v) for k, v in data['pools'].items()):
            raise ValueError('B mapping differs')
        save(out / 'model_audit.json', model_audit)
        tables, inputs, mapping, audit = build_design(base_tables, data['pools'], p, args.alpha, args.shuffle_seed)
        save(out / 'design.json', audit)
        np.savez(out / 'feedback_and_inputs.npz', user_ids=ids, calibration_rating_marginal=p[data['pools']['calibration']].astype(np.float64).mean(1), **tables, **inputs)
        state_dim = len(HabitSession(p, tables['E2'], emb, 0, np.random.default_rng(0), inputs['R4'], args,
                                    action_metrics(p, tables['E2'], args.tau)).state())
        for arm in OLD_ARMS:
            checkpoint(base / f'seed_{seed}/{arm}/best.pt', args.device, state_dim, p.shape[1], args.hidden)
        pref = preflight(data, p, emb, tables, args, seed)
        save(out / 'preflight.json', pref)
        print(f'{seed} calibration density: ' + str(audit['calibration_reference']), flush=True)
        if args.preflight_only:
            continue
        results, group_results, probe_results = {}, {}, {}
        reused = {a: dict(checkpoint_sha256=manifest[f'seed_{seed}/{a}/best.pt'],
                    selection=read(base / f'seed_{seed}/{a}/selection.json')) for a in OLD_ARMS}
        if len({v['selection']['initial_sha256'] for v in reused.values()}) != 1:
            raise ValueError('Original policy initializations differ')
        save(out / 'reused_policies.json', reused)
        for arm, (env, _) in ARMS.items():
            metrics = action_metrics(p, tables[env], args.tau)
            if arm in OLD_ARMS:
                policy = checkpoint(base / f'seed_{seed}/{arm}/best.pt', args.device, state_dim, p.shape[1], args.hidden)
            else:
                policy = train(out / arm, arm, args, seed, data, p, tables[env], emb, inputs[arm], metrics, pools)
                if read(out / arm / 'selection.json')['initial_sha256'] != reused['R0']['selection']['initial_sha256']:
                    raise ValueError('New and original policy initializations differ')
            for destination in DESTINATIONS:
                dm = action_metrics(p, tables[destination], args.tau)
                # Explicit KEEP-TRAINING-INPUT protocol, including z-score coordinates.
                rows = evaluate(policy, pools['test'], data, p, tables[destination], emb, inputs[arm], args, seed, 2, dm)
                key = arm + '_in_' + destination
                save(out / (key + '_test.json'), rows)
                results[key], group_results[key] = extra_summary(rows, p.shape[1], ids, data['groups'])
            probe = probes(policy, arm, pools['test'], data, p, tables, emb, inputs, mapping, args, seed)
            save(out / (arm + '_paired_probes.json'), probe)
            probe_results[arm] = probe['summary']
            save(out / 'results.json', results)
            print(f'{seed} completed {arm} evaluations/probes', flush=True)
        for env in DESTINATIONS:
            met = action_metrics(p, tables[env], args.tau)
            for baseline in ('random', 'greedy_rating', 'greedy_feedback'):
                rows = evaluate(baseline, pools['test'], data, p, tables[env], emb, np.zeros_like(tables[env]), args, seed, 2, met)
                key = baseline + '_in_' + env
                save(out / (key + '_test.json'), rows)
                results[key], group_results[key] = extra_summary(rows, p.shape[1], ids, data['groups'])
        save(out / 'results.json', results)
        save(out / 'group_results.json', group_results)
        save(out / 'probe_summary.json', probe_results)
        all_results[str(seed)] = results
        save(output / 'results.json', all_results)
    if source_manifest(base, args.seeds) != manifest:
        raise RuntimeError('Original artifacts changed during run')
    save(output / 'source_preservation.json', dict(status='passed', files=len(manifest)))
    if not args.preflight_only:
        from .report import report
        from .verify import verify
        report(output)
        verify(output)
    print(f'Completed E2 {"preflight" if args.preflight_only else "supplement"}: {output}', flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('em-root', 'base-root', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--raw', type=Path, default=Path('data/YahooR3/data_raw'))
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--seeds', type=int, nargs='+')
    parser.add_argument('--alpha', type=float, default=4.)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--preflight-only', action='store_true')
    cli = parser.parse_args(argv)
    original = read(cli.base_root / 'config.json')['args']
    if cli.smoke != bool(original['smoke']):
        parser.error('--smoke must match the original run; formal runs require formal source artifacts')
    if set(original['arms']) != set(OLD_ARMS) or original['preflight_only']:
        parser.error('Original run must contain all R0-R6 trained policies')
    seeds = cli.seeds if cli.seeds is not None else original['seeds']
    if len(set(seeds)) != len(seeds) or not seeds or not set(seeds) <= set(original['seeds']):
        parser.error('Seeds must be a unique nonempty subset of the original seeds')
    if not np.isfinite(cli.alpha) or cli.alpha <= 0 or cli.threads < 1:
        parser.error('Invalid alpha or threads')
    # Inherit all learning/evaluation settings; never silently compare a new budget to the old one.
    args = SimpleNamespace(**{**original, **vars(cli), 'seeds': seeds, 'arms': list(NEW_ARMS)})
    return args


if __name__ == '__main__':
    run(parse_args())
