import numpy as np
from scipy.stats import rankdata


def correlation(x,y):
    if len(x)<3 or np.ptp(x)==0 or np.ptp(y)==0: return None
    x,y=rankdata(x),rankdata(y)
    return float(np.corrcoef(x,y)[0,1])


def interval(values):
    values=[v for v in values if v is not None and np.isfinite(v)]
    return dict(ci95=np.quantile(values,[.025,.975]).tolist() if values else None,valid_resamples=len(values))


def bootstrap_correlation(x,y,rng,reps):
    point=correlation(x,y)
    values=[]
    for _ in range(reps):
        ix=rng.integers(len(x),size=len(x)) if len(x) else np.array([],int)
        values.append(correlation(x[ix],y[ix]))
    return dict(users=len(x),spearman=point,**interval(values))


def paired_mean(left,right,rng,reps):
    d=np.asarray(left)-np.asarray(right)
    if not len(d):return dict(users=0,mean=None,ci95=None)
    vals=[float(d[rng.integers(len(d),size=len(d))].mean()) for _ in range(reps)]
    return dict(users=len(d),mean=float(d.mean()),**interval(vals))
