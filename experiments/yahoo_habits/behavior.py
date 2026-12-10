"""A: pooled association. B: questionnaire-free individual enrichment, not ground truth."""
import csv
import numpy as np
from .data import save, priors, smooth, questionnaire_scores, behavior_scores
from .statistics import interval, bootstrap_correlation


def pooled(active, random):
    a=active.sum(0)+.5; r=random.sum(0)+.5
    a=a/a.sum();r=r/r.sum()
    return dict(active=a.tolist(),random=r.tolist(),enrichment=(a/r).tolist(),scores=behavior_scores(a,r).tolist())


def group_analysis(data, out, reps, seed):
    out.mkdir(); a,r,q=data['active'],data['random'],data['q']
    scores=questionnaire_scores(q); result={}
    for split,ix in data['pools'].items():
        reports={}
        for dim,name in enumerate(('high_bias','extreme_bias')):
            bins=np.sign(scores[ix,dim]).astype(int)
            cells={}
            for b,label in [(-1,'negative'),(0,'zero'),(1,'positive')]:
                users=ix[bins==b]
                if not len(users): cells[label]={'users':0};continue
                point=pooled(a[users],r[users]);rng=np.random.default_rng([seed,dim,b+1,len(ix)])
                samples=np.array([pooled(a[t],r[t])['scores'] for t in
                                  (rng.choice(users,len(users),replace=True) for _ in range(reps))])
                cells[label]=dict(users=len(users),small_group=len(users)<20,**point,
                                  score_ci95=np.quantile(samples,[.025,.975],axis=0).T.tolist())
            # Contrast positive minus negative groups; users remain paired across sources.
            neg,pos=ix[bins==-1],ix[bins==1]
            if len(neg) and len(pos):
                rng=np.random.default_rng([seed,dim,len(ix),19])
                deltas=[]
                for _ in range(reps):
                    x=rng.choice(pos,len(pos),replace=True);y=rng.choice(neg,len(neg),replace=True)
                    deltas.append(pooled(a[x],r[x])['scores'][dim]-pooled(a[y],r[y])['scores'][dim])
                contrast=dict(difference=pooled(a[pos],r[pos])['scores'][dim]-pooled(a[neg],r[neg])['scores'][dim],**interval(deltas))
            else: contrast=None
            reports[name]={'bins':cells,'positive_minus_negative':contrast}
        result[split]=reports
    save(out/'results.json',dict(primary_split='test',bin_rule='sign of questionnaire contrast; no outcome-based merging',
         intervals='paired-source users resampled within fixed questionnaire bins; descriptive 95% intervals, not multiplicity-adjusted',results=result))
    return result


def individual_analysis(data,out,reps,draws,strengths,seed):
    out.mkdir();a,r,q=data['active'],data['random'],data['q']
    pa,pr=priors(a,r,data['pools']['calibration']);qs=questionnaire_scores(q)
    reports={}; split_of={int(i):k for k,v in data['pools'].items() for i in v}
    for strength in strengths:
        ap=a+strength*pa;rp=r+strength*pr
        bs=behavior_scores(smooth(a,pa,strength),smooth(r,pr,strength))
        lo=np.empty_like(bs);hi=np.empty_like(bs)
        # Conditional Dirichlet composition uncertainty, NOT an identified recording-probability posterior.
        for i,uid in enumerate(data['ids']):
            rng=np.random.default_rng([seed,int(uid),int(strength*1000)])
            sample=behavior_scores(rng.dirichlet(ap[i],draws),rng.dirichlet(rp[i],draws))
            lo[i],hi[i]=np.quantile(sample,[.025,.975],axis=0)
        report={}
        for split,ix in data['pools'].items():
            slices={'all':ix,'nonconstant_questionnaire':ix[np.ptp(q[ix],axis=1)>0],
                    'history_10_19':ix[a[ix].sum(1)<20],
                    'history_20_49':ix[(a[ix].sum(1)>=20)&(a[ix].sum(1)<50)],'history_50_plus':ix[a[ix].sum(1)>=50]}
            report[split]={}
            for sl,users in slices.items():
                metrics={}
                for d,name in enumerate(('high_bias','extreme_bias')):
                    corr=bootstrap_correlation(qs[users,d],bs[users,d],np.random.default_rng([seed,d,len(users)]),reps)
                    direction=np.where(lo[users,d]>0,1,np.where(hi[users,d]<0,-1,0))
                    self_direction=np.sign(qs[users,d])
                    comparable=(direction!=0)&(self_direction!=0)
                    metrics[name]=dict(**corr,behavior_direction_uncertain=int((direction==0).sum()),
                         questionnaire_zero_contrast=int((self_direction==0).sum()),
                         direction_match=int(((direction==self_direction)&comparable).sum()),
                         direction_opposite=int(((direction!=self_direction)&comparable).sum()),
                         not_comparable=int((~comparable).sum()))
                report[split][sl]=metrics
        with (out/f'users_strength_{strength:g}.csv').open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['user_id','split','history_count','constant_questionnaire','q_high','q_extreme',
                'behavior_high','behavior_extreme','high_low95','high_high95','extreme_low95','extreme_high95'])
            for i,uid in enumerate(data['ids']): w.writerow([uid,split_of[i],int(a[i].sum()),int(np.ptp(q[i])==0),*qs[i],*bs[i],lo[i,0],hi[i,0],lo[i,1],hi[i,1]])
        reports[str(strength)]=report
    save(out/'results.json',dict(primary_strength=5.,sensitivity_strengths=strengths,results=reports,
         prior_active=pa.tolist(),prior_random=pr.tolist(),
         limitation='Questionnaire-free relative enrichment proxy. Sparse random ratings, exposure selection and shrinkage limit individual interpretation. Conditional Dirichlet intervals omit prior-estimation uncertainty and dependence between sources; not objective truth or simultaneous confidence sets.'))
    return reports
