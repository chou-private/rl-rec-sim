"""C: held-out record prediction, with identical questionnaire-free random-rating covariates."""
import copy
import numpy as np
import torch
from torch import nn
from experiments.yahoo_recording.core import recording_distribution, count_nll, metrics
from .data import save, priors, smooth, donors
from .statistics import paired_mean


class Predictor(nn.Module):
    def __init__(self, baseline, hidden=8):
        super().__init__()
        self.base=nn.Parameter(torch.logit(baseline).clone())
        self.net=nn.Sequential(nn.Linear(5,hidden),nn.Tanh(),nn.Linear(hidden,5))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)

    def forward(self,q):return torch.sigmoid(self.base+self.net(q)).clamp(1e-6,1-1e-6)


def prediction_inputs(active, random, calibration, strength):
    # Held-out active counts are targets only; never affect p or initialization.
    _,prior=priors(active,random,calibration)
    p=smooth(random,prior,strength)
    baseline=np.clip(active[calibration].sum(0)/(1000*p[calibration].sum(0)),1e-5,1-1e-5)
    return p,baseline


def fit_predictor(q,p,counts,pools,baseline,seed,epochs,patience,hidden=8):
    torch.manual_seed(seed)
    model=Predictor(torch.as_tensor(baseline,dtype=torch.float32),hidden)
    qt,pt,ct=[torch.as_tensor(x,dtype=torch.float32) for x in (q,p,counts)]
    cal,val=pools['calibration'],pools['validation']
    opt=torch.optim.Adam(model.parameters(),lr=.01)
    def objective(ix,regularize=False):
        loss=count_nll(recording_distribution(pt[ix],model(qt[ix])),ct[ix],1000).mean()
        return loss+(.001*model.net(qt[ix]).square().mean() if regularize else 0)
    with torch.no_grad():best=float(objective(val))
    state=copy.deepcopy(model.state_dict());best_epoch=0;stale=0;history=[]
    for epoch in range(1,epochs+1):
        opt.zero_grad();loss=objective(cal,True)
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite predictor loss')
        loss.backward();opt.step()
        with torch.no_grad():v=float(objective(val))
        history.append(dict(epoch=epoch,train_objective=float(loss.detach()),validation_nll=v))
        if v<best-1e-10:best=v;state=copy.deepcopy(model.state_dict());best_epoch=epoch;stale=0
        else:stale+=1
        if stale>=patience:break
    model.load_state_dict(state)
    return model,dict(epoch=best_epoch,validation_nll=best,history=history)


def prediction_analysis(data,out,args):
    out.mkdir();p,baseline=prediction_inputs(data['active'],data['random'],data['pools']['calibration'],args.prediction_strength)
    normalized=(data['q']-3)/2
    save(out/'covariate_audit.json',dict(random_rating_pseudocount=args.prediction_strength,baseline_mu=baseline.tolist(),
       target='historical active count vector (five stars plus missing); held-out histories never enter covariates',
       covariate='each user ten random ratings, smoothed to calibration-only random prior; no questionnaire in preference estimate',
       limitation='conditional historical-record prediction, not future online behavior; random ratings are intentional test covariates, not prediction targets'))
    results={};maps={}
    for permutation in args.shuffle_seeds:
        mapping=donors(data['pools'],len(p),permutation)
        maps[str(permutation)]=data['ids'][mapping].tolist()
    save(out/'donor_user_ids.json',dict(user_ids=data['ids'].tolist(),donors=maps))
    for seed in args.seeds:
        seed_out=out/f'seed_{seed}';seed_out.mkdir()
        inputs={'P0_zero':np.zeros_like(normalized),'P1_own':normalized}
        for permutation in args.shuffle_seeds:
            inputs[f'P2_shuffle_{permutation}']=normalized[donors(data['pools'],len(p),permutation)]
        result={};metrics_by_arm={}
        for name,q in inputs.items():
            model,selection=fit_predictor(q,p,data['active'],data['pools'],baseline,seed,args.prediction_epochs,args.patience)
            torch.save(model.state_dict(),seed_out/f'{name}.pt');save(seed_out/f'{name}_selection.json',selection)
            # Reload to verify exactly the persisted predictor is evaluated.
            restored=Predictor(torch.as_tensor(baseline,dtype=torch.float32))
            restored.load_state_dict(torch.load(seed_out/f'{name}.pt',map_location='cpu',weights_only=True))
            ix=data['pools']['test']
            with torch.no_grad():
                m=metrics(torch.as_tensor(p[ix],dtype=torch.float32),restored(torch.as_tensor(q[ix],dtype=torch.float32)),
                          torch.as_tensor(data['active'][ix],dtype=torch.float32),1000)
            metrics_by_arm[name]=m
            result[name]={k:float(v.mean()) for k,v in m.items()}
            save(seed_out/f'{name}_test.json',dict(user_ids=data['ids'][ix].tolist(),metrics={k:v.tolist() for k,v in m.items()}))
            print(f'Prediction {seed} {name}: NLL={result[name]["record_nll"]:.6f}',flush=True)
        comparisons={}
        for other in [k for k in inputs if k!='P1_own']:
            comparisons['P1_own_minus_'+other]={k:paired_mean(metrics_by_arm['P1_own'][k],metrics_by_arm[other][k],
                     np.random.default_rng(args.analysis_seed),args.bootstrap) for k in metrics_by_arm[other]}
        save(seed_out/'paired_user_intervals.json',comparisons)
        results[str(seed)]=result
    save(out/'results.json',results)
    # Initialization seeds and shuffle repetitions are kept distinct, never treated as independent users.
    summary={}
    for name in next(iter(results.values())):
        summary[name]={metric:dict(mean=float(np.mean([r[name][metric] for r in results.values()])),
                     sd=float(np.std([r[name][metric] for r in results.values()],ddof=1)) if len(results)>1 else None)
                       for metric in next(iter(results.values()))[name]}
    save(out/'summary.json',summary)
    return results
