"""Descriptive consistency; constant-vector rank correlations are undefined, never zero."""
import csv
import numpy as np
from scipy.stats import rankdata

PATTERNS = ['high', 'low', 'u_shaped', 'flat', 'other']


def patterns(values, threshold=.2):
    # Scale-invariant relative shape. 'Other' prevents forced flat labels for inverted-U shapes.
    x = np.asarray(values, float)
    x = x / np.maximum(x.max(1, keepdims=True), 1e-12)
    low, high, middle = x[:,:2].mean(1), x[:,3:].mean(1), x[:,2]
    # Treat exact mathematical threshold values consistently (e.g. 1 - 4/5).
    tol = 1e-10
    flat = np.ptp(x, axis=1) < threshold - tol
    ushape = (low-middle >= threshold - tol) & (high-middle >= threshold - tol)
    return np.select([flat,ushape,high-low>=threshold-tol,low-high>=threshold-tol], [3,2,0,1],default=4)


def consistency(q, propensity, ids, pools, output):
    qg, pg = patterns(q), patterns(propensity)
    ranks = [rankdata(x,axis=1) for x in (q,propensity)]
    a,b = [x-x.mean(1,keepdims=True) for x in ranks]
    denom = np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)
    corr = np.divide((a*b).sum(1),denom,out=np.full(len(q),np.nan),where=denom>0)
    norm = np.linalg.norm(q,axis=1)*np.linalg.norm(propensity,axis=1)
    cosine = np.divide((q*propensity).sum(1),norm,out=np.full(len(q),np.nan),where=norm>0)
    groups = {'survey':qg,'estimated':pg,'agreement':(qg==pg)&(qg!=4)}
    split_of = {int(i):name for name,ix in pools.items() for i in ix}
    with (output/'consistency_users.csv').open('w',newline='') as f:
        writer=csv.writer(f); writer.writerow(['user_id','split','survey_pattern','estimated_pattern','agreement','spearman','cosine'])
        for i,u in enumerate(ids):
            writer.writerow([u,split_of[i],PATTERNS[qg[i]],PATTERNS[pg[i]],int(groups['agreement'][i]),
                             corr[i] if np.isfinite(corr[i]) else '',cosine[i] if np.isfinite(cosine[i]) else ''])
    def describe(ix):
        mat=np.zeros((5,5),int); np.add.at(mat,(qg[ix],pg[ix]),1)
        valid=corr[ix][np.isfinite(corr[ix])]
        cos=cosine[ix][np.isfinite(cosine[ix])]
        return dict(users=len(ix),undefined_spearman=int((~np.isfinite(corr[ix])).sum()),
                    spearman_quantiles=np.quantile(valid,[0,.25,.5,.75,1]).tolist() if len(valid) else None,
                    mean_spearman=float(valid.mean()) if len(valid) else None,
                    cosine_quantiles=np.quantile(cos,[0,.25,.5,.75,1]).tolist() if len(cos) else None,
                    patterns=PATTERNS,confusion=mat.tolist(),
                    matched=int(groups['agreement'][ix].sum()),
                    unresolved=int(((qg[ix]==4)|(pg[ix]==4)).sum()),
                    flat_questionnaire=int((np.ptp(q[ix],axis=1)==0).sum()))
    reports={}
    for name,ix in {'all':np.arange(len(ids)),**pools}.items():
        reports[name]=dict(all=describe(ix),nonconstant_questionnaire=describe(ix[np.ptp(q[ix],axis=1)>0]))
    return groups,reports


def feedback_tables(q, propensity, marginal, calibration, mode):
    """Fit only a single scale on calibration users, then freeze for validation/test."""
    if mode=='probability':
        survey=(q-1)/4
        base=propensity/np.maximum(propensity.max(1,keepdims=True),1e-12)
        target=float((survey[calibration]*marginal[calibration]).sum(1).mean())
        # The proposal's alpha <= 1 can be infeasible; clipping permits matching without invalid probabilities.
        maximum=float((marginal[calibration]*(base[calibration]>0)).sum(1).mean())
        if target > maximum+1e-10:
            raise ValueError('Estimated mechanism cannot attain questionnaire reference rate')
        if target == 0:
            alpha=0.
        else:
            lo,hi=0.,1.
            while float((np.minimum(1,hi*base[calibration])*marginal[calibration]).sum(1).mean()) < target-1e-12:
                hi*=2
            for _ in range(60):
                mid=(lo+hi)/2
                if (np.minimum(1,mid*base[calibration])*marginal[calibration]).sum(1).mean()<target:
                    lo=mid
                else: hi=mid
            alpha=hi
        estimated=np.minimum(1,alpha*base)
        params=dict(alpha=alpha,clipped_cells=int((alpha*base>1).sum()))
    else:
        survey=(q>=4).astype(float)
        target=float((survey[calibration]*marginal[calibration]).sum(1).mean())
        # Include ties at kth rank; never arbitrarily split identical estimated probabilities.
        candidates=[]
        for m in range(6):
            table=np.zeros_like(propensity) if m==0 else (propensity>=np.sort(propensity,axis=1)[:,5-m,None]).astype(float)
            rate=float((table[calibration]*marginal[calibration]).sum(1).mean())
            candidates.append((abs(rate-target),m,table,rate))
        _,m,estimated,_=min(candidates,key=lambda x:(x[0],x[1]))
        params=dict(top_m=m,ties='included; rate matching is approximate')
    actual=float((estimated[calibration]*marginal[calibration]).sum(1).mean())
    tables={'E0':np.ones_like(survey),'E1':survey,'E2':estimated}
    for name,row in [('E4_high',[0,0,0,1,1]),('E4_extremes',[1,1,0,0,1]),('E4_low',[1,1,0,0,0])]:
        tables[name]=np.broadcast_to(np.array(row,float),q.shape).copy()
    return tables,dict(mode=mode,reference='uniform items; calibration users only',target_rate=target,
                       estimated_rate=actual,rate_gap=actual-target,**params)
