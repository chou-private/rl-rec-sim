"""Seven matched-dimensional DQNs: original section-2.3 E2 and explicit habit inputs."""
import argparse
import copy
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from experiments.yahoo_selective.environment import Session,summarize
from experiments.yahoo_selective.run import load_b
from experiments.yahoo_downstream.core import QNetwork,Replay,double_target,masked_argmax,digest
from .data import load_data,section23,donors,save

ARMS={'R0':('E0','zero'),'R1':('E1','zero'),'R2':('E1','own'),'R3':('E1','shuffle'),
      'R4':('E2','zero'),'R5':('E2','own'),'R6':('E2','shuffle')}


def build_tables(data):
    mu,audit=section23(data)
    return {'E0':np.ones_like(mu),'E1':(data['q']-1)/4,'E2':mu},audit


def profile_inputs(tables,pools,seed):
    n=len(tables['E0']);mapping=donors(pools,n,seed)
    inputs={}
    for arm,(env,mode) in ARMS.items():
        inputs[arm]=np.zeros((n,5),np.float32) if mode=='zero' else tables[env][mapping if mode=='shuffle' else np.arange(n)].astype(np.float32)
    return inputs,mapping


def action_metrics(p,table,tau):
    return dict(feedback=np.einsum('uir,ur->ui',p,table),rating=p@np.arange(1,6),low=p[:,:,:tau].sum(-1))


class HabitSession(Session):
    def __init__(self,p,table,emb,user,rng,profile,args,metrics):
        super().__init__(p,table,emb,user,rng,'raw',args.k,args.tau,args.horizon)
        self.profile=profile[user].copy();self.gamma=args.gamma;self.metrics=metrics
        self.expected_feedback=[];self.reference_feedback=[];self.expected_rating=[];self.low_risk=[]

    def state(self):return np.r_[super().state(),self.profile].astype(np.float32)

    def step(self,action):
        if self.done or not 0<=action<self.p.shape[1] or not self.mask()[action]:raise ValueError('Invalid action')
        fb=self.metrics['feedback'][self.user]
        reference=float(fb[self.mask()].mean())
        reward,done=super().step(action)
        self.expected_feedback.append(float(fb[action]));self.reference_feedback.append(reference)
        self.expected_rating.append(float(self.metrics['rating'][self.user,action]));self.low_risk.append(float(self.metrics['low'][self.user,action]))
        return reward,done

    def result(self):
        return dict(**super().result(),discounted_return=float(sum(self.gamma**t*r for t,r in enumerate(self.rewards))),
           expected_feedback=self.expected_feedback.copy(),reference_feedback=self.reference_feedback.copy(),
           expected_rating=self.expected_rating.copy(),low_risk=self.low_risk.copy())


def summary(rows,n_items):
    result=summarize(rows,n_items)
    if not rows:return result
    result['mean_discounted_return']=float(np.mean([r['discounted_return'] for r in rows]))
    for key in ('expected_feedback','reference_feedback','expected_rating','low_risk'):
        result['mean_'+key]=float(np.mean([v for r in rows for v in r[key]]))
    result['feedback_advantage']=result['mean_expected_feedback']-result['mean_reference_feedback']
    for previous,name in [(0,'after_silence'),(1,'after_feedback')]:
        selected=[(r,t) for r in rows for t in range(1,r['steps']) if r['flags'][t-1]==previous]
        result[name+'_steps']=len(selected)
        for key in ('expected_feedback','expected_rating','low_risk'):
            result[name+'_'+key]=float(np.mean([r[key][t] for r,t in selected])) if selected else None
    return result


def select_action(policy,state,mask,device):
    with torch.no_grad():
        return int(masked_argmax(policy(torch.as_tensor(state[None],device=device)),torch.as_tensor(mask[None],device=device)).item())


@torch.no_grad()
def evaluate(policy,users,data,p,table,emb,profile,args,seed,split,metrics):
    rows=[]
    for user in users:
        for rep in range(args.eval_repeats):
            env=HabitSession(p,table,emb,user,np.random.default_rng([seed,split,int(data['ids'][user]),rep]),profile,args,metrics)
            action_rng=np.random.default_rng([seed,split,int(data['ids'][user]),rep,999])
            while not env.done:
                if isinstance(policy,str):
                    if policy=='random':action=int(action_rng.choice(np.flatnonzero(env.mask())))
                    else:
                        values=metrics['rating' if policy=='greedy_rating' else 'feedback'][user]
                        action=int(np.where(env.mask(),values,-np.inf).argmax())
                else: action=select_action(policy,env.state(),env.mask(),args.device)
                env.step(action)
            rows.append(dict(user_id=int(data['ids'][user]),replicate=rep,**env.result()))
    return rows


def train(out,arm,args,seed,data,p,table,emb,profile,metrics,pools):
    out.mkdir();torch.manual_seed(seed)
    rng=np.random.default_rng(seed);erng=np.random.default_rng(seed+1);rrng=np.random.default_rng(seed+2)
    def fresh():return HabitSession(p,table,emb,int(rng.choice(pools['calibration'])),erng,profile,args,metrics)
    env=fresh();dim=len(env.state());policy=QNetwork(dim,p.shape[1],args.hidden).to(args.device)
    initial=digest_tensor_state(policy.state_dict());target=copy.deepcopy(policy).eval()
    opt=torch.optim.Adam(policy.parameters(),lr=.001);replay=Replay(args.capacity,dim,p.shape[1])
    best=-np.inf;updates=0;history=[];feedback=0;reward_sum=0.;loss_sum=0.;epoch_updates=0
    for step in range(1,args.epochs*args.steps+1):
        state=env.state();mask=env.mask()
        action=int(rng.choice(np.flatnonzero(mask))) if step<=args.warmup or rng.random()<.1 else select_action(policy,state,mask,args.device)
        reward,done=env.step(action);feedback+=env.flags[-1];reward_sum+=reward
        replay.add(state,action,reward,env.state(),done,env.mask())
        if step>=args.warmup and replay.size>=args.batch:
            s,a,r,ns,d,m=replay.sample(rrng,args.batch,args.device)
            with torch.no_grad(): y=double_target(policy(ns),target(ns),m,r,d,args.gamma)
            loss=F.smooth_l1_loss(policy(s).gather(1,a[:,None]).flatten(),y)
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite DQN loss')
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(policy.parameters(),10);opt.step()
            updates+=1;epoch_updates+=1;loss_sum+=float(loss.detach())
            if updates%320==0:target.load_state_dict(policy.state_dict())
        if done:env=fresh()
        if step%args.steps==0:
            rows=evaluate(policy,pools['validation'],data,p,table,emb,profile,args,seed,1,metrics)
            val=summary(rows,p.shape[1]);score=val['mean_discounted_return']
            history.append(dict(epoch=step//args.steps,steps=step,updates=updates,validation=val,
                  train_feedback_rate=feedback/args.steps,train_reward_per_step=reward_sum/args.steps,
                  mean_td_loss=loss_sum/epoch_updates if epoch_updates else None))
            if score>best:
                best=score
                torch.save(dict(state_dict=policy.state_dict(),state_dim=dim,hidden=args.hidden,n_items=p.shape[1]),out/'best.pt')
                save(out/'selection.json',dict(epoch=step//args.steps,validation_discounted_return=best,
                   criterion='mean sum gamma^t observed raw rating; earliest tie',initial_sha256=initial))
            save(out/'history.json',history)
            if step//args.steps==10:torch.save(policy.state_dict(),out/'epoch_10.pt')
            print(f'{seed} {arm} epoch {step//args.steps}/{args.epochs} discounted={score:.5f} feedback={feedback/args.steps:.5f}',flush=True)
            feedback=0;reward_sum=loss_sum=0.;epoch_updates=0
    if updates==0:raise RuntimeError('No DQN updates')
    cp=torch.load(out/'best.pt',map_location=args.device,weights_only=True)
    restored=QNetwork(cp['state_dim'],cp['n_items'],cp['hidden']).to(args.device)
    restored.load_state_dict(cp['state_dict']);return restored.eval()


def digest_tensor_state(state):
    import hashlib
    return hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in state.values())).hexdigest()


def preflight(data,p,emb,tables,args,seed):
    result={};cal=data['pools']['calibration'];users=cal[:args.smoke_users] if args.smoke else cal
    for name,table in tables.items():
        metrics=action_metrics(p,table,args.tau)
        reference=metrics['feedback'][cal].mean(1)
        zero=np.zeros_like(table)
        rows=evaluate('random',users,data,p,table,emb,zero,args,seed,0,metrics)
        result[name]=dict(reference_rate=float(reference.mean()),reference_rate_quantiles=np.quantile(reference,[0,.25,.5,.75,1]).tolist(),
              random_rollout=summary(rows,p.shape[1]),no_feedback_episode_rate=float(np.mean([r['feedback']==0 for r in rows])),
              mean_feedback_count=float(np.mean([r['feedback'] for r in rows])),
              probability_min=float(table.min()),probability_max=float(table.max()),
              sparse_feedback_warning=bool(reference.mean()<.05))
    return result


def cross_specs(arm):
    env,_=ARMS[arm]
    return list(dict.fromkeys([env,'E1','E2']))


def run(args):
    torch.set_num_threads(args.threads)
    data=load_data(args.raw,args.em_root,args.smoke)
    tables,audit=build_tables(data);inputs,mapping=profile_inputs(tables,data['pools'],args.shuffle_seed)
    args.output.mkdir(parents=True,exist_ok=False)
    save(args.output/'config.json',dict(args={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
         arms=ARMS,data_audit=data['audit'],source_hashes={str(p):digest(p) for p in
           [*Path(__file__).parent.glob('*.py'),Path('experiments/yahoo_selective/run.py'),Path('experiments/yahoo_selective/environment.py'),Path('experiments/yahoo_em/data.py'),Path('experiments/yahoo_downstream/core.py')]},
         torch=torch.__version__,numpy=np.__version__,state='frozen B user + ordered 3 interactions + 5 raw feedback-probability inputs'))
    save(args.output/'section23.json',audit)
    save(args.output/'pools.json',{k:data['ids'][v].tolist() for k,v in data['pools'].items()})
    save(args.output/'donors.json',dict(user_ids=data['ids'].tolist(),donor_user_ids=data['ids'][mapping].tolist(),seed=args.shuffle_seed))
    np.savez(args.output/'feedback_and_inputs.npz',user_ids=data['ids'],**tables,**inputs)
    pools={k:v[:args.smoke_users] for k,v in data['pools'].items()} if args.smoke else data['pools']
    save(args.output/'evaluated_pools.json',{k:data['ids'][v].tolist() for k,v in pools.items()})
    all_results={}
    for seed in args.seeds:
        out=args.output/f'seed_{seed}';out.mkdir()
        ids,bpools,p,emb,model_audit=load_b(args.em_root,seed,args.device)
        if not np.array_equal(ids,data['ids']) or any(not np.array_equal(bpools[k],v) for k,v in data['pools'].items()):raise ValueError('B mapping differs')
        save(out/'model_audit.json',model_audit)
        pref=preflight(data,p,emb,tables,args,seed);save(out/'preflight.json',pref)
        print(f'{seed} calibration reference rates: '+str({k:round(v['reference_rate'],5) for k,v in pref.items()}),flush=True)
        if args.preflight_only:continue
        result={};probes={}
        from .probes import probe_policy
        for arm in args.arms:
            env,_=ARMS[arm];metrics=action_metrics(p,tables[env],args.tau)
            policy=train(out/arm,arm,args,seed,data,p,tables[env],emb,inputs[arm],metrics,pools)
            for destination in cross_specs(arm):
                dm=metrics if destination==env else action_metrics(p,tables[destination],args.tau)
                # Keep TRAINING input source in E3; never silently replace E1 questionnaire by E2 truth.
                rows=evaluate(policy,pools['test'],data,p,tables[destination],emb,inputs[arm],args,seed,2,dm)
                key=arm+'_in_'+destination;save(out/f'{key}_test.json',rows);result[key]=summary(rows,p.shape[1])
            probe=probe_policy(policy,arm,pools['test'],data,p,tables,emb,inputs,args,seed)
            save(out/f'{arm}_paired_probes.json',probe);probes[arm]=probe['summary']
            save(out/'results.json',result)
        for env in tables:
            met=action_metrics(p,tables[env],args.tau)
            for baseline in ('random','greedy_rating','greedy_feedback'):
                rows=evaluate(baseline,pools['test'],data,p,tables[env],emb,np.zeros_like(tables[env]),args,seed,2,met)
                key=baseline+'_in_'+env;save(out/f'{key}_test.json',rows);result[key]=summary(rows,p.shape[1])
        save(out/'results.json',result);save(out/'probe_summary.json',probes);all_results[str(seed)]=result
        save(args.output/'results.json',all_results)
    if not args.preflight_only:
        from .report import rl_report
        rl_report(args.output)
    print(f'Completed {"preflight" if args.preflight_only else "seven-arm RL"}: {args.output}',flush=True)


def parse_args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--em-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--raw',type=Path,default=Path('data/YahooR3/data_raw'));p.add_argument('--device',default='cpu')
    p.add_argument('--seeds',type=int,nargs='+',default=[2022,2023,2024]);p.add_argument('--arms',nargs='+',choices=list(ARMS),default=list(ARMS))
    p.add_argument('--smoke',action='store_true');p.add_argument('--preflight-only',action='store_true')
    p.add_argument('--gamma',type=float,default=.9)
    for name,default in dict(epochs=20,steps=10000,warmup=1000,batch=128,capacity=20000,hidden=128,
            eval_repeats=5,k=2,tau=2,horizon=30,threads=2,smoke_users=5,shuffle_seed=20261209,probe_steps=3).items():
        p.add_argument('--'+name.replace('_','-'),type=int,default=default)
    a=p.parse_args()
    if min(a.epochs,a.steps,a.batch,a.hidden,a.eval_repeats,a.k,a.threads,a.smoke_users,a.probe_steps)<1 or a.warmup<0 or a.capacity<a.batch or a.epochs*a.steps<max(a.batch,a.warmup) or not 0<=a.gamma<=1 or not 1<=a.tau<=5 or not 1<=a.horizon<=1000 or min(a.seeds+[a.shuffle_seed])<0:
        p.error('Invalid RL configuration')
    if len(set(a.seeds))!=len(a.seeds) or len(set(a.arms))!=len(a.arms):p.error('Duplicate seeds or arms')
    return a


if __name__=='__main__':run(parse_args())
