"""Evaluate paired second recommendations after revealing or hiding the first rating."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from .core import QNetwork, digest, load_artifacts, state_vector
from .feedback import rating_distribution, save


def state(emb, user, actions, values, seen):
    return np.r_[state_vector(actions, values, emb, user=user), np.float32(seen)]


@torch.no_grad()
def compare(policy, users, ids, emb, probabilities, expected, table, device):
    rows = []
    for u in users:
        initial = state(emb, u, [], [], 0)
        first = int(policy(torch.as_tensor(initial[None], device=device)).argmax().item())
        states = [state(emb, u, [first], [0.], 0)]
        states.extend(state(emb, u, [first], [r/4], 1) for r in range(5))
        scores = policy(torch.as_tensor(np.stack(states), device=device))
        scores[:, first] = -torch.inf
        hidden, *revealed = scores.argmax(1).tolist()
        for star, seen in enumerate(revealed):
            row = dict(user=int(ids[u]), first_item=first+1, first_star=star+1,
                       weight=float(probabilities[u, first, star]), switched=int(hidden!=seen))
            for label, item in [('hidden', hidden), ('revealed', seen)]:
                row[label+'_item'] = item+1
                row[label+'_rating'] = float(expected[u, item])
                row[label+'_feedback'] = float(probabilities[u, item] @ table[u])
            rows.append(row)
    return rows


def summarize(rows):
    weights = [r['weight'] for r in rows]
    def avg(key):
        return float(np.average([r[key] for r in rows], weights=weights))
    result = dict(users=len({r['user'] for r in rows}), switch_rate=avg('switched'))
    for key in ('rating', 'feedback'):
        for label in ('hidden', 'revealed'):
            result[label+'_'+key] = avg(label+'_'+key)
        result['delta_'+key] = result['revealed_'+key]-result['hidden_'+key]
    return result


def run(args):
    root = args.feedback_root
    config = json.loads((root/'config.json').read_text())
    train = config['args']
    ids, _, pools, matrices, emb, audit = load_artifacts(args.em_root, train['seed'])
    if audit['sha256'] != config['artifacts']['sha256']:
        raise ValueError('DeepFM artifacts do not match DQN training')
    users = pools['test']
    if train['smoke_users']:
        users = users[:train['smoke_users']]
    users = users[:args.limit or None]
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    expected = matrices['B']
    p = rating_distribution(args.em_root, train['seed'], expected, args.device)
    results = {}
    with np.load(root/'feedback_tables.npz') as tables:
        if not np.array_equal(tables['user_ids'], ids):
            raise ValueError('Feedback table user IDs differ')
        for source in ('eq7_raw','eq7_scaled'):
            for bonus in (0., .1):
                arm = f'{source}_bonus_{bonus:g}'
                model = QNetwork(len(state(emb, users[0], [], [], 0)), expected.shape[1], train['hidden']).to(args.device)
                path = root/f'{arm}.pt'
                model.load_state_dict(torch.load(path, map_location=args.device, weights_only=True))
                rows = compare(model.eval(), users, ids, emb, p, expected, tables[source], args.device)
                # The original held-out rollout used the same greedy initial state.
                original = {r['user']:r['actions'][0]+1 for r in json.loads((root/f'{arm}_test.json').read_text())}
                if any(original[r['user']] != r['first_item'] for r in rows):
                    raise ValueError(f'{arm}: first action differs from original evaluation')
                with (args.output/f'{arm}.csv').open('w', newline='') as f:
                    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
                changed = [r for r in rows if r['switched']]
                results[arm] = dict(checkpoint_sha256=digest(path), overall=summarize(rows),
                                    switched_only=summarize(changed) if changed else None,
                                    by_first_star={str(s):summarize([r for r in rows if r['first_star']==s])
                                                   for s in range(1,6)})
                print(arm, results[arm]['overall'], flush=True)
    save(args.output/'summary.json', results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--feedback-root', type=Path, required=True)
    parser.add_argument('--em-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--limit', type=int, default=0, help='Maximum test users; zero evaluates all')
    args = parser.parse_args()
    if args.limit < 0:
        parser.error('limit must be nonnegative')
    run(args)
