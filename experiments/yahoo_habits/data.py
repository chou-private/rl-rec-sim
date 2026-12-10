import json
from pathlib import Path
import numpy as np
from experiments.yahoo_em.data import load_yahoo, estimate_propensities, propensity_table, PREFIX
from experiments.yahoo_recording.core import rating_counts
from experiments.yahoo_downstream.core import digest


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False))


def load_data(raw, em_root, smoke=False):
    """Load data with original EM user IDs, never infer row identity from array position."""
    ratings, random, groups, original, _, audit = load_yahoo(raw)
    ids = np.load(em_root/'original_user_ids.npy', allow_pickle=False)
    if ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer) or not len(ids) or len(np.unique(ids)) != len(ids) or ids.min()<1 or ids.max()>5400:
        raise ValueError('Invalid EM user mapping')
    ix = ids-1
    mapping = np.full(5400,-1,int); mapping[ix] = np.arange(len(ix))
    random = random[mapping[random[:,0]]>=0].copy()
    random[:,0] = mapping[random[:,0]]
    ratings, groups = ratings[ix], groups[ix]
    if (em_root/'groups.npy').exists() and not np.array_equal(groups,np.load(em_root/'groups.npy',allow_pickle=False)):
        raise ValueError('EM groups differ from original section-2.3 groups')
    split_ids = json.loads((em_root/'splits.json').read_text())
    if set(split_ids) != {'calibration','validation','test'}: raise ValueError('Invalid split names')
    lookup = {int(u):i for i,u in enumerate(ids)}
    pools = {k:np.array([lookup[u] for u in v],int) for k,v in split_ids.items()}
    if any(not len(v) for v in pools.values()) or sorted(np.concatenate(list(pools.values())).tolist()) != list(range(len(ids))):
        raise ValueError('Splits do not partition users')
    if not smoke and (len(ids)!=5400 or [len(pools[k]) for k in ('calibration','validation','test')]!=[3238,1078,1084]):
        raise ValueError('Formal mode needs full 5400-user B artifacts; use --smoke for subsets')
    original_audit = em_root/'data_audit.json'
    if original_audit.exists() and json.loads(original_audit.read_text())['sha256'] != audit['sha256']:
        raise ValueError('Raw data hashes differ from EM training')
    q = np.loadtxt(Path(raw)/(PREFIX+'survey-answers.txt'),dtype=int)[ix,1:6]
    active, randomized = rating_counts(ratings, random)
    return dict(ids=ids,pools=pools,q=q,groups=groups,ratings=ratings,random_rows=random,
                active=active,random=randomized,audit=dict(raw=audit,mapping_sha256=digest(em_root/'original_user_ids.npy'),
                splits_sha256=digest(em_root/'splits.json')))


def section23(data):
    if set(data['groups'][data['pools']['calibration']].tolist()) != set(range(5)):
        raise ValueError('Section 2.3 needs calibration users in all five original groups')
    global_mu, group_mu, audit = estimate_propensities(data['ratings'],data['random_rows'],data['groups'],data['pools']['calibration'])
    table = propensity_table(global_mu,group_mu,.5)
    return table[data['groups']], dict(eta=.5,estimate=audit,group_mu_smoothed=table.tolist(),
                                    rule='original Q2-Q6 five groups; calibration random labels only; no feedback-rate rescaling')


def donors(pools, n_users, seed):
    rng=np.random.default_rng(seed); mapping=np.arange(n_users)
    for ix in pools.values(): mapping[ix]=rng.permutation(ix)
    return mapping


def priors(active, random, calibration):
    # No questionnaire, held-out histories, or B embeddings are used in these priors.
    def pool(x):
        counts=x[calibration].sum(0)+.5
        return counts/counts.sum()
    return pool(active),pool(random)


def smooth(counts, prior, strength):
    if strength<=0 or not np.isfinite(strength): raise ValueError('Positive finite strength required')
    return (counts+strength*prior)/(counts.sum(-1,keepdims=True)+strength)


def questionnaire_scores(q):
    return np.stack([q[:,3:].mean(1)-q[:,:2].mean(1),
                     q[:,[0,1,3,4]].mean(1)-q[:,2]],axis=1)


def behavior_scores(active_distribution, random_distribution):
    """Log relative enrichment: positive-vs-negative, then extremes-vs-neutral."""
    a,r=active_distribution,random_distribution
    log=lambda x:np.log(np.maximum(x,1e-300))
    log_low=log(a[...,:2].sum(-1))-log(r[...,:2].sum(-1))
    log_high=log(a[...,3:].sum(-1))-log(r[...,3:].sum(-1))
    log_mid=log(a[...,2])-log(r[...,2])
    log_ext=log(a[...,:2].sum(-1)+a[...,3:].sum(-1))-log(r[...,:2].sum(-1)+r[...,3:].sum(-1))
    return np.stack([log_high-log_low,log_ext-log_mid],axis=-1)
