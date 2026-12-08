"""Run the November proposal: E0/E1/E2/E3/E4, subgroup DQNs, and reward ablations."""
import argparse
import copy
import json
from pathlib import Path
import platform

import numpy as np
import torch
from torch.nn import functional as F

from experiments.yahoo_downstream.core import QNetwork, Replay, double_target, masked_argmax, digest
from experiments.yahoo_em.model import CategoricalDeepFM
from .environment import Session, summarize
from .analysis import consistency, feedback_tables, PATTERNS


def save(path, value):
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False,ensure_ascii=False))


@torch.no_grad()
def load_b(root, seed, device):
    ids=np.load(root/'original_user_ids.npy',allow_pickle=False)
    if ids.ndim!=1 or len(set(ids.tolist()))!=len(ids) or not np.issubdtype(ids.dtype,np.integer) or ids.min()<1 or ids.max()>5400:
        raise ValueError('Invalid original user IDs')
    lookup={int(u):i for i,u in enumerate(ids)}
    splits=json.loads((root/'splits.json').read_text())
    if set(splits)!={'calibration','validation','test'}:
        raise ValueError('Expected calibration/validation/test splits')
    pools={k:np.array([lookup[u] for u in v],int) for k,v in splits.items()}
    if any(not len(v) for v in pools.values()) or sorted(np.concatenate(list(pools.values())).tolist())!=list(range(len(ids))):
        raise ValueError('Splits must partition users exactly')
    path=root/f'seed_{seed}/B/best.pt'
    ck=torch.load(path,map_location='cpu',weights_only=True)
    if ck['n_users']!=len(ids) or ck['n_items']!=1000:
        raise ValueError('Checkpoint dimensions differ from Yahoo mapping')
    model=CategoricalDeepFM(*(ck[k] for k in ('n_users','n_items','dim','hidden')))
    model.load_state_dict(ck['state_dict']); model.to(device).eval()
    p=np.empty((len(ids),1000,5),np.float32)
    for start in range(0,len(ids)*1000,8192):
        u,i=np.divmod(np.arange(start,min(start+8192,len(ids)*1000)),1000)
        p[u,i]=model(torch.as_tensor(u,device=device),torch.as_tensor(i,device=device)).softmax(-1).cpu().numpy()
    expected=path.parent/'expected_ratings.npy'
    if expected.exists() and not np.allclose(p@np.arange(1,6),np.load(expected,allow_pickle=False),atol=1e-4):
        raise ValueError('Frozen B does not reproduce saved predictions')
    emb={k:ck['state_dict'][f'{k}.weight'].numpy().copy() for k in ('user','item')}
    if not np.isfinite(p).all() or not np.allclose(p.sum(-1),1,atol=1e-6) or any(not np.isfinite(x).all() for x in emb.values()):
        raise ValueError('Nonfinite model probabilities or embeddings')
    audit={str(x):digest(x) for x in [path,root/'original_user_ids.npy',root/'splits.json']}
    return ids,pools,p,emb,audit


def estimate(args, ids, pools, seed):
    paths={k:args.raw/f'ydata-ymusic-rating-study-v1_0-{k}.txt' for k in ('train','test','survey-answers')}
    raw={k:np.loadtxt(v,dtype=int) for k,v in paths.items()}
    survey=raw['survey-answers']
    if survey.shape!=(5400,7) or not np.isin(survey[:,:6],np.arange(1,6)).all():
        raise ValueError('Unexpected original questionnaire format')
    q=survey[ids-1,1:6].astype(float)
    counts=np.zeros((5400,5),float)
    a=raw['train']; a=a[(a[:,0]>=1)&(a[:,0]<=5400)]
    np.add.at(counts,(a[:,0]-1,a[:,2]-1),1)
    counts=counts[ids-1]
    cal=pools['calibration']; random=raw['test']
    def marginal(users):
        r=random[np.isin(random[:,0],ids[users]),2]
        if len(r)!=10*len(users): raise ValueError('Expected ten random ratings per calibration user')
        hist=np.bincount(r,minlength=6)[1:].astype(float)+.5
        return hist/hist.sum()
    global_marginal=marginal(cal)
    # Independent of Q2-Q6, but a proxy: assumes the common random-rating marginal for each person.
    pooled=(counts[cal].sum(0)+.5)/(counts[cal].sum()+2.5)
    history=(counts+args.history_prior*pooled)/(counts.sum(1,keepdims=True)+args.history_prior)
    history_ratio=history/global_marginal
    # Reproduce the prior Q1 pooled recording estimator, with audited half-count smoothing.
    group=(survey[ids-1,0]>=4).astype(int)
    mu=np.empty((2,5)); group_audit=[]
    for g in range(2):
        ix=cal[group[cal]==g]
        if not len(ix):
            ix=cal; fallback=True
        else: fallback=False
        beta=marginal(ix)
        unconstrained=counts[ix].sum(0)/(len(ix)*1000*beta)
        mu[g]=np.clip(unconstrained,1e-8,1)
        group_audit.append(dict(group=g,users=len(ix),fallback_global=fallback,raw=unconstrained.tolist(),
                                clipped=int((unconstrained!=mu[g]).sum())))
    audit=dict(source=args.propensity_source,q1_groups=group_audit,history_prior=args.history_prior,
               hashes={str(v):digest(v) for v in paths.values()},
               limitation='Historical recording is not exposure-conditioned feedback. History ratio uses a pooled preference denominator; questionnaire-network outputs are not independent behavioral evidence.')
    selected={'q1':mu[group],'history':history_ratio}.get(args.propensity_source)
    if args.propensity_source=='recording':
        from experiments.yahoo_recording.core import Recording
        root=args.recording_root
        if json.loads((root/'splits.json').read_text())!={k:ids[v].tolist() for k,v in pools.items()}:
            raise ValueError('Recording and B splits must match')
        hashes=json.loads((root/'data_audit.json').read_text())['sha256']
        if hashes['survey-answers']!=digest(paths['survey-answers']): raise ValueError('Questionnaire hash differs')
        hidden=json.loads((root/'config.json').read_text())['args']['hidden']
        model=Recording(torch.full((5,),.1),True,hidden)
        cp=root/f'seed_{seed}/own.pt'
        model.load_state_dict(torch.load(cp,map_location='cpu',weights_only=True))
        with torch.no_grad(): selected=model.eval()(torch.as_tensor((q-3)/2,dtype=torch.float32)).numpy()
        audit['checkpoint_sha256']=digest(cp)
    if not np.isfinite(selected).all() or np.any(selected<0) or np.any(selected.max(1)<=0):
        raise ValueError('Invalid propensity shape')
    return q,selected,history_ratio,audit


def session(args,p,table,emb,user,rng,reward):
    return Session(p,table,emb,user,rng,reward,args.k,args.tau,args.horizon)


@torch.no_grad()
def evaluate(policy, users, ids, p, table, emb, args, seed, reward, split):
    rows=[]
    for user in users:
        for rep in range(args.eval_repeats):
            # Common random numbers by original user, replicate and split; no arm-specific streams.
            env=session(args,p,table,emb,user,np.random.default_rng([seed,split,int(ids[user]),rep]),reward)
            while not env.done:
                if isinstance(policy,str):
                    if policy=='random':
                        action=int(np.random.default_rng([seed,split,int(ids[user]),rep, len(env.actions),99]).choice(np.flatnonzero(env.mask())))
                    else:
                        scores=p[user]@np.arange(1,6) if policy=='greedy_rating' else p[user]@table[user]
                        action=int(np.where(env.mask(),scores,-np.inf).argmax())
                else:
                    scores=policy(torch.as_tensor(env.state()[None],device=args.device))
                    action=int(masked_argmax(scores,torch.as_tensor(env.mask()[None],device=args.device)).item())
                env.step(action)
            rows.append(dict(user_id=int(ids[user]),replicate=rep,**env.result()))
    return rows


def train(args,seed,pools,ids,p,table,emb,reward,out):
    out.mkdir()
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed); env_rng=np.random.default_rng(seed+1); replay_rng=np.random.default_rng(seed+2)
    env=session(args,p,table,emb,int(rng.choice(pools['calibration'])),env_rng,reward)
    policy=QNetwork(len(env.state()),p.shape[1],args.hidden).to(args.device)
    target=copy.deepcopy(policy).eval()
    opt=torch.optim.Adam(policy.parameters(),lr=.001)
    replay=Replay(args.capacity,len(env.state()),p.shape[1])
    history=[]; best=-np.inf; updates=0
    for step in range(1,args.epochs*args.steps+1):
        state=env.state(); mask=env.mask()
        if step<=args.warmup or rng.random()<.1: action=int(rng.choice(np.flatnonzero(mask)))
        else:
            with torch.no_grad(): action=int(masked_argmax(policy(torch.as_tensor(state[None],device=args.device)),torch.as_tensor(mask[None],device=args.device)).item())
        r,done=env.step(action)
        replay.add(state,action,r,env.state(),done,env.mask())
        if step>=args.warmup and replay.size>=args.batch:
            s,a,rr,ns,d,m=replay.sample(replay_rng,args.batch,args.device)
            with torch.no_grad(): y=double_target(policy(ns),target(ns),m,rr,d,.9)
            loss=F.smooth_l1_loss(policy(s).gather(1,a[:,None]).flatten(),y)
            if not torch.isfinite(loss): raise RuntimeError('Nonfinite loss')
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(policy.parameters(),10); opt.step()
            updates+=1
            if updates%320==0: target.load_state_dict(policy.state_dict())
        if done: env=session(args,p,table,emb,int(rng.choice(pools['calibration'])),env_rng,reward)
        if step%args.steps==0:
            rows=evaluate(policy,pools['validation'],ids,p,table,emb,args,seed,reward,1)
            metrics=summarize(rows,p.shape[1]); score=metrics['mean_return']
            history.append(dict(epoch=step//args.steps,steps=step,updates=updates,validation=metrics))
            if score>best:
                best=score
                torch.save(policy.state_dict(),out/'best.pt')
                save(out/'selection.json',dict(epoch=step//args.steps,validation_return=best,rule='own-environment observed return; ties choose earliest'))
            save(out/'history.json',history)
            print(f'{out.name} epoch {step//args.steps}/{args.epochs}: validation return={score:.5f}',flush=True)
    if not updates: raise ValueError('No gradient updates')
    policy.load_state_dict(torch.load(out/'best.pt',map_location=args.device,weights_only=True))
    return policy.eval()


def slices(rows,groups,ids,n_items):
    lookup={int(u):i for i,u in enumerate(ids)}
    resolved=(groups['survey']!=4)&(groups['estimated']!=4)
    result={'all':summarize(rows,n_items)}
    for label,mask in [('consistent',groups['agreement']),('inconsistent',resolved&~groups['agreement']),('unresolved',~resolved)]:
        result[label]=summarize([r for r in rows if mask[lookup[r['user_id']]]],n_items)
    for source in ('survey','estimated'):
        for g,name in enumerate(PATTERNS):
            result[f'{source}_{name}']=summarize([r for r in rows if groups[source][lookup[r['user_id']]]==g],n_items)
    return result


def aggregate(results):
    # Each seed is one repeat. Do not pool seed x user rows as independent observations.
    keys=sorted(set().union(*(r.keys() for r in results.values())))
    output={}
    for key in keys:
        rows=[r[key]['all'] for r in results.values() if key in r]
        metrics={}
        for metric in rows[0]:
            values=[r[metric] for r in rows if r.get(metric) is not None]
            if not values: continue
            a=np.asarray(values,float)
            metrics[metric]=dict(mean=a.mean(0).tolist(),sd=a.std(0,ddof=1).tolist() if len(a)>1 else None,n_seeds=len(a))
        output[key]=metrics
    return output


def run(args):
    torch.set_num_threads(args.threads)
    args.output.mkdir(parents=True,exist_ok=False)
    save(args.output/'config.json',dict(args={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
         python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,
         source_hashes={str(p):digest(p) for p in [*Path(__file__).parent.glob('*.py'),Path('experiments/yahoo_downstream/core.py'),Path('experiments/yahoo_em/model.py')]},
         implementation='Standalone Double DQN, reuses prior controlled downstream core; not legacy EasyRL4Rec collector'))
    results={}
    for seed in args.seeds:
        out=args.output/f'seed_{seed}'; out.mkdir()
        ids,pools,p,emb,audit=load_b(args.em_root,seed,args.device)
        if not args.smoke_users and (len(ids)!=5400 or [len(pools[k]) for k in ('calibration','validation','test')]!=[3238,1078,1084]):
            raise ValueError('Formal run requires 5400-user artifacts and 3238/1078/1084 splits; use --smoke-users for a smoke test')
        q,propensity,history_ratio,paudit=estimate(args,ids,pools,seed)
        groups,report=consistency(q,propensity,ids,pools,out)
        save(out/'consistency.json',report)
        secondary=out/'history_proxy'; secondary.mkdir()
        _,report=consistency(q,history_ratio,ids,pools,secondary); save(secondary/'consistency.json',report)
        tables,rate_audit=feedback_tables(q,propensity,p.mean(1,dtype=np.float64),pools['calibration'],args.trigger)
        save(out/'audit.json',dict(model=audit,propensity=paudit,feedback_calibration=rate_audit))
        np.savez(out/'feedback_tables.npz',user_ids=ids,propensity=propensity,**tables)
        save(out/'full_pools.json',{k:ids[v].tolist() for k,v in pools.items()})
        full_pools=pools
        if args.smoke_users: pools={k:v[:args.smoke_users] for k,v in full_pools.items()}
        save(out/'evaluated_pools.json',{k:ids[v].tolist() for k,v in pools.items()})
        result={}
        for reward in args.rewards:
            for arm in args.arms:
                key=f'{reward}_{arm}'
                policy=train(args,seed,pools,ids,p,tables[arm],emb,reward,out/key)
                # Cross-evaluation includes E3=E1->E2, plus same-environment controls.
                destinations=('E0','E1','E2') if arm in ('E0','E1','E2') else (arm,)
                for dest in destinations:
                    name=f'{key}_in_{dest}'
                    rows=evaluate(policy,pools['test'],ids,p,tables[dest],emb,args,seed,reward,2)
                    save(out/f'{name}_test.json',rows)
                    result[name]=slices(rows,groups,ids,p.shape[1])
            for dest in ('E0','E1','E2'):
                for baseline in ('random','greedy_rating','greedy_feedback'):
                    rows=evaluate(baseline,pools['test'],ids,p,tables[dest],emb,args,seed,reward,2)
                    name=f'{reward}_{baseline}_in_{dest}'
                    result[name]=slices(rows,groups,ids,p.shape[1]); save(out/f'{name}_test.json',rows)
            if args.subgroups:
                for arm,source in [('E1','survey'),('E2','estimated')]:
                    if arm not in args.arms:
                        continue
                    for g,label in enumerate(PATTERNS):
                        sub={k:v[groups[source][v]==g] for k,v in full_pools.items()}
                        if args.smoke_users: sub={k:v[:args.smoke_users] for k,v in sub.items()}
                        name=f'{reward}_{arm}_subgroup_{label}'
                        if any(not len(v) for v in sub.values()):
                            save(out/f'{name}_skipped.json',dict(reason='Empty user pool',counts={k:len(v) for k,v in sub.items()})); continue
                        policy=train(args,seed,sub,ids,p,tables[arm],emb,reward,out/name)
                        save(out/name/'pools.json',{k:ids[v].tolist() for k,v in sub.items()})
                        rows=evaluate(policy,sub['test'],ids,p,tables[arm],emb,args,seed,reward,2)
                        save(out/f'{name}_test.json',rows); result[name]=slices(rows,groups,ids,p.shape[1])
        save(out/'results.json',result); results[str(seed)]=result
        save(args.output/'results.json',results); save(args.output/'summary.json',aggregate(results))
    from .report import write_report
    write_report(args.output)
    print(f'Completed. Results: {args.output}',flush=True)


def parse_args():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--em-root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--raw',type=Path,default=Path('data/YahooR3/data_raw'))
    parser.add_argument('--recording-root',type=Path)
    parser.add_argument('--propensity-source',choices=['q1','history','recording'],default='q1')
    parser.add_argument('--trigger',choices=['probability','deterministic'],default='probability')
    parser.add_argument('--rewards',nargs='+',choices=['raw','centered'],default=['raw','centered'])
    parser.add_argument('--arms',nargs='+',choices=['E0','E1','E2','E4_high','E4_extremes','E4_low'],default=['E0','E1','E2','E4_high','E4_extremes','E4_low'])
    parser.add_argument('--subgroups',action='store_true')
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--seeds',nargs='+',type=int,default=[2022,2023,2024])
    parser.add_argument('--history-prior',type=float,default=20.)
    for name,default in dict(epochs=10,steps=10000,warmup=1000,batch=128,hidden=128,capacity=20000,k=2,tau=2,horizon=30,eval_repeats=5,smoke_users=0,threads=2).items():
        parser.add_argument('--'+name.replace('_','-'),type=int,default=default)
    args=parser.parse_args()
    if min(args.epochs,args.steps,args.batch,args.hidden,args.k,args.eval_repeats,args.threads)<=0 or args.warmup<0 or args.smoke_users<0 or not 1<=args.tau<=5 or not 1<=args.horizon<=1000 or args.capacity<args.batch or args.epochs*args.steps<max(args.batch,args.warmup) or not np.isfinite(args.history_prior) or args.history_prior<=0 or any(s<0 for s in args.seeds):
        parser.error('Invalid experiment configuration')
    if args.propensity_source=='recording' and args.recording_root is None: parser.error('--recording-root is required')
    if any(len(v)!=len(set(v)) for v in (args.seeds,args.arms,args.rewards)): parser.error('Duplicate seeds/arms/rewards')
    return args


if __name__=='__main__': run(parse_args())
