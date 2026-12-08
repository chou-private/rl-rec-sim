"""Single-seed six-arm Yahoo DQN with selective rating feedback."""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.yahoo_em.model import CategoricalDeepFM
from .core import digest, QNetwork, Replay, double_target, masked_argmax, state_vector, load_artifacts


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False))


@torch.no_grad()
def rating_distribution(root, seed, expected, device):
    checkpoint = torch.load(root / f'seed_{seed}/B/best.pt', map_location='cpu', weights_only=True)
    model = CategoricalDeepFM(*(checkpoint[k] for k in ('n_users', 'n_items', 'dim', 'hidden')))
    model.load_state_dict(checkpoint['state_dict'])
    model.to(device).eval()
    p = np.empty((*expected.shape, 5), np.float32)
    for start in range(0, expected.size, 8192):
        ix = np.arange(start, min(start + 8192, expected.size))
        u, i = np.divmod(ix, expected.shape[1])
        batch = model(torch.as_tensor(u, device=device), torch.as_tensor(i, device=device))
        p[u, i] = batch.softmax(-1).cpu().numpy()
        if not np.allclose(p[u, i] @ np.arange(1, 6), expected[u, i], atol=1e-4):
            raise ValueError('Frozen model does not reproduce saved predictions')
    return p


def feedback_tables(raw, ids, cal, marginal, rate, prior):
    def read(name):
        return np.loadtxt(raw / f'ydata-ymusic-rating-study-v1_0-{name}.txt', dtype=int)
    survey = read('survey-answers')[ids-1, 1:6]
    historical = read('train')
    random = read('test')
    random = random[np.isin(random[:, 0], ids[cal])]
    random_dist = np.bincount(random[:, 2], minlength=6)[1:] + .5
    random_dist /= random_dist.sum()
    all_counts = np.zeros((historical[:, 0].max(), 5), dtype=int)
    np.add.at(all_counts, (historical[:, 0]-1, historical[:, 2]-1), 1)
    counts = all_counts[ids-1]
    pooled = counts[cal].sum(0) + .5
    pooled /= pooled.sum()
    history = (counts + prior * pooled) / (counts.sum(1, keepdims=True) + prior)
    weights = {'common': np.broadcast_to(pooled/random_dist, survey.shape),
               'survey': survey, 'history': history/random_dist}
    tables = {}
    for name, w in weights.items():
        # Match each user's reference feedback frequency under uniform candidate sampling.
        reference = marginal
        if name == "common":
            reference = marginal[cal].mean(0)
        tables[name] = match_rate(w, reference, rate)
    return tables


def match_rate(w, reference, rate):
    lo = np.zeros((len(w), 1))
    hi = 1 / w.min(1, keepdims=True)
    for _ in range(48):
        mid = (lo + hi) / 2
        below = (reference * np.minimum(1, mid*w)).sum(1, keepdims=True) < rate
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    return np.minimum(1, hi*w)



@torch.no_grad()
def equation7_tables(args, ids, pools, marginal):
    from experiments.yahoo_recording.core import Recording

    root = args.recording_root
    splits = json.loads((root/'splits.json').read_text())
    for name, indices in pools.items():
        if sorted(ids[indices].tolist()) != sorted(splits[name]):
            raise ValueError(f'Recording and DeepFM user splits differ: {name}')
    answers = args.raw/'ydata-ymusic-rating-study-v1_0-survey-answers.txt'
    hashes = json.loads((root/'data_audit.json').read_text())['sha256']
    if digest(answers) != hashes['survey-answers']:
        raise ValueError('Recording model questionnaire mismatch')
    features = (np.loadtxt(answers, dtype=int)[ids-1, 1:6]-3)/2
    hidden = json.loads((root/'config.json').read_text())['args']['hidden']
    model = Recording(torch.full((5,), .1), True, hidden)
    checkpoint = root/f'seed_{args.seed}/own.pt'
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
    raw = model.eval()(torch.as_tensor(features, dtype=torch.float32)).numpy()
    if not np.all((raw > 0) & (raw < 1)):
        raise ValueError('Invalid equation (7) output')
    scaled = match_rate(raw.astype(np.float64), marginal, args.rate)
    achieved = (scaled*marginal).sum(1)
    if not np.allclose(achieved, args.rate, atol=1e-7):
        raise ValueError('Calibration failed')
    save(args.output/'recording_audit.json', dict(checkpoint_sha256=digest(checkpoint),
         raw_mean_reference_rate=float((raw*marginal).sum(1).mean()),
         scaled_mean_reference_rate=float(achieved.mean()), clipped_cells=int((scaled==1).sum())))
    return {'eq7_raw':raw, 'eq7_scaled':scaled}


def episode(policy, user, emb, cdf, expected, table, bonus, args, rng, learn=None):
    actions, feedback, flags = [], [], []
    mask = np.ones(expected.shape[1], bool)
    state = np.r_[state_vector([], [], emb, user=user), np.float32(0)]
    streak = lows = 0
    total = predicted_sum = 0.
    while True:
        if learn and (learn['steps'] < args.warmup or learn['rng'].random() < .1):
            action = int(learn['rng'].choice(np.flatnonzero(mask)))
        else:
            with torch.no_grad():
                values = policy(torch.as_tensor(state[None], device=args.device))
                action = int(masked_argmax(values, torch.as_tensor(mask[None], device=args.device)).item())
        draw, gate = rng.random(2)
        star = int(np.searchsorted(cdf[user, action], draw, side='right'))
        seen = gate < table[user, star]
        value = star/4 if seen else 0.
        reward = value + bonus*seen
        lows += int(star < 2)
        streak = streak+1 if star < 2 else 0
        actions.append(action)
        feedback.append(value)
        flags.append(int(seen))
        mask[action] = False
        done = streak >= 2 or len(actions) >= 30
        total += reward
        predicted_sum += expected[user, action]
        ns = np.r_[state_vector(actions, feedback, emb, user=user), np.float32(np.mean(flags[-3:]))]
        if learn:
            replay = learn['replay']
            replay.add(state, action, reward, ns, done, mask)
            learn['steps'] += 1
            if learn['steps'] >= args.warmup and replay.size >= args.batch:
                s, a, r, nxt, d, m = replay.sample(learn['sampling'], args.batch, args.device)
                target = learn['target']
                with torch.no_grad():
                    y = double_target(policy(nxt), target(nxt), m, r, d, .9)
                loss = F.smooth_l1_loss(policy(s).gather(1, a[:, None]).flatten(), y)
                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite DQN loss')
                learn['opt'].zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 10)
                learn['opt'].step()
                learn['updates'] += 1
                if learn['updates'] % 320 == 0:
                    target.load_state_dict(policy.state_dict())
        state = ns
        if done or (learn and learn['steps'] == learn['limit']):
            return dict(actions=actions, steps=len(actions), feedback=sum(flags), reward=float(total),
                        low=lows, low_exit=int(streak>=2), predicted_sum=float(predicted_sum))


def run(args):
    torch.set_num_threads(2)
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    ids, _, pools, matrices, emb, audit = load_artifacts(args.em_root, args.seed)
    save(out/'config.json', dict(args={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}, artifacts=audit))
    expected = matrices['B']
    p = rating_distribution(args.em_root, args.seed, expected, args.device)
    marginal = p.mean(1, dtype=np.float64)
    if args.recording_root:
        tables = equation7_tables(args, ids, pools, marginal)
    else:
        tables = feedback_tables(args.raw, ids, pools['calibration'], marginal, args.rate, args.prior)
    np.savez(out/'feedback_tables.npz', user_ids=ids, **tables)
    np.cumsum(p, axis=2, out=p)
    p[:, :, -1] = 1.
    if args.smoke_users:
        pools = {k:v[:args.smoke_users] for k,v in pools.items()}
    dim = len(state_vector([], [], emb, user=0))+1
    summaries = {}
    for name, table in tables.items():
        for bonus in (0., .1):
            arm = f'{name}_bonus_{bonus:g}'
            torch.manual_seed(args.seed)
            rng = np.random.default_rng(args.seed)
            env = np.random.default_rng(args.seed+1)
            policy = QNetwork(dim, expected.shape[1], args.hidden).to(args.device)
            learn = dict(steps=0, updates=0, target=copy.deepcopy(policy), opt=torch.optim.Adam(policy.parameters(),lr=.001),
                         replay=Replay(args.capacity,dim,expected.shape[1]),rng=rng,sampling=np.random.default_rng(args.seed+2))
            def evaluate(pool, split):
                rows = []
                for u in pool:
                    draws = np.random.default_rng([args.seed, split, int(ids[u])])
                    rows.append(dict(user=int(ids[u]), **episode(policy,u,emb,p,expected,table,bonus,args,draws)))
                steps = sum(r['steps'] for r in rows)
                mean = lambda key: float(np.mean([r[key] for r in rows]))
                return rows, dict(mean_steps=mean('steps'), mean_return=mean('reward'),
                                  low_exit_rate=mean('low_exit'), feedback_rate=sum(r['feedback'] for r in rows)/steps,
                                  low_rate=sum(r['low'] for r in rows)/steps,
                                  mean_predicted=sum(r['predicted_sum'] for r in rows)/steps)
            best = -np.inf
            for epoch in range(args.epochs):
                learn['limit'] = (epoch+1)*args.steps
                while learn['steps'] < learn['limit']:
                    episode(policy,int(rng.choice(pools['calibration'])),emb,p,expected,table,bonus,args,env,learn)
                _, metrics = evaluate(pools['validation'],1)
                print(f'{arm} epoch {epoch+1}/{args.epochs} validation return {metrics["mean_return"]:.4f}', flush=True)
                if metrics['mean_return'] > best:
                    best = metrics['mean_return']
                    torch.save(policy.state_dict(),out/f'{arm}.pt')
            if not learn['updates']:
                raise ValueError('No DQN updates')
            policy.load_state_dict(torch.load(out/f'{arm}.pt',weights_only=True,map_location=args.device))
            rows, summary = evaluate(pools['test'],2)
            save(out/f'{arm}_test.json', rows)
            summaries[arm] = dict(**summary, updates=learn['updates'], steps=learn['steps'])
            print(arm,summaries[arm],flush=True)
    save(out/'summary.json', summaries)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--em-root',type=Path,required=True)
    parser.add_argument('--recording-root',type=Path,help='Run four equation (7) arms using the frozen own-questionnaire checkpoint')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--raw',type=Path,default=Path('data/YahooR3/data_raw'))
    parser.add_argument('--device',default='cpu')
    for key,default in dict(seed=2022,epochs=10,steps=10000,warmup=1000,batch=128,hidden=128,capacity=20000,smoke_users=0).items():
        parser.add_argument('--'+key.replace('_','-'),type=int,default=default)
    parser.add_argument('--rate',type=float,default=.3)
    parser.add_argument('--prior',type=float,default=20.)
    args = parser.parse_args()
    if not (0<args.rate<1 and args.prior>0 and min(args.epochs,args.steps,args.batch,args.hidden)>0
            and args.capacity>=args.batch and args.steps*args.epochs>=max(args.warmup,args.batch)):
        parser.error('Invalid feedback or training configuration')
    run(args)
