"""Aggregate saved seed summaries, retain slices, export CSV and optional figures."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np


def summarize_seeds(results):
    collected={}
    for seed,arms in results.items():
        for arm,slices in arms.items():
            for name,metrics in slices.items():
                if metrics.get('users',0)==0: continue
                for metric,value in metrics.items():
                    if value is None: continue
                    if isinstance(value,list):
                        entries=[(f'{metric}_{i+1}',v) for i,v in enumerate(value)]
                    else: entries=[(metric,value)]
                    for field,v in entries: collected.setdefault((arm,name,field),[]).append((seed,float(v)))
    rows=[]
    for (arm,name,metric),values in sorted(collected.items()):
        x=np.array([v for _,v in values])
        rows.append(dict(arm=arm,slice=name,metric=metric,n_seeds=len(x),mean=float(x.mean()),
                         sd=float(x.std(ddof=1)) if len(x)>1 else None))
    return rows


def write_report(root,figures=False):
    results=json.loads((root/'results.json').read_text())
    rows=summarize_seeds(results)
    with (root/'summary_by_slice.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['arm','slice','metric','n_seeds','mean','sd'])
        writer.writeheader(); writer.writerows(rows)
    # Pair the policies within each seed under the SAME evaluation mechanism.
    contrasts={}
    for reward in ('raw','centered'):
        for env in ('E1','E2'):
            pairs=[(f'{reward}_{env}_in_{env}',f'{reward}_E0_in_{env}')]
            if env=='E2': pairs.append((f'{reward}_E1_in_E2',f'{reward}_E2_in_E2'))
            for left,right in pairs:
                differences={}
                for seed,arms in results.items():
                    if left not in arms or right not in arms: continue
                    slices={}
                    for name,l in arms[left].items():
                        r=arms[right][name]
                        if not l['users'] or not r['users']: continue
                        metrics={}
                        for key,v in l.items():
                            if key in ('users','episodes') or v is None or r.get(key) is None: continue
                            metrics[key]=(np.asarray(v)-np.asarray(r[key])).tolist()
                        slices[name]={'users':l['users'],**metrics}
                    differences[seed]={'difference':slices}
                contrasts[left+' minus '+right]=summarize_seeds(differences)
    (root/'paired_seed_differences.json').write_text(json.dumps(contrasts,indent=2,allow_nan=False))
    if figures:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        for reward in ('raw','centered'):
            fig,axes=plt.subplots(1,2,figsize=(11,4))
            for arm in ('E0','E1','E2','E4_high','E4_extremes','E4_low'):
                key=f'{reward}_{arm}_in_{arm}'
                points=[r for r in rows if r['arm']==key and r['slice']=='all']
                if not points: continue
                values={r['metric']:r for r in points}
                axes[0].plot(range(1,6),[values[f'rating_distribution_{i}']['mean'] for i in range(1,6)],marker='o',label=arm)
                axes[1].bar(arm,values['feedback_rate']['mean'],yerr=values['feedback_rate']['sd'] or 0,capsize=3)
            axes[0].set(xlabel='Sampled latent rating',ylabel='Recommendation share',xticks=range(1,6))
            axes[0].legend(); axes[1].set(ylabel='Feedback rate',ylim=(0,1.05))
            axes[1].tick_params(axis='x',labelrotation=35)
            fig.suptitle(f'{reward}: seed means (feedback error bars: seed SD)')
            fig.tight_layout(); fig.savefig(root/f'{reward}_behavior.png',dpi=160); plt.close(fig)
    return len(rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path); parser.add_argument('--figures',action='store_true')
    args=parser.parse_args()
    print(f'Exported {write_report(args.root,args.figures)} summary rows')
