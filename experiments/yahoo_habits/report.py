"""Tables, paired seed differences and optional diagnostic figures, no metric selection."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from .data import save


def seed_summary(results):
    output={}
    keys=sorted(set().union(*(r.keys() for r in results.values())))
    for key in keys:
        rows=[r[key] for r in results.values() if key in r]
        metrics={}
        for metric in rows[0]:
            values=[r[metric] for r in rows if r.get(metric) is not None]
            if not values:continue
            a=np.asarray(values,float)
            metrics[metric]=dict(mean=a.mean(0).tolist(),sd=a.std(0,ddof=1).tolist() if len(a)>1 else None,n_seeds=len(a))
        output[key]=metrics
    return output


def rl_report(root,figures=False):
    results=json.loads((root/'results.json').read_text());summaries=seed_summary(results)
    save(root/'summary.json',summaries)
    with (root/'summary.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['arm','metric','mean','sd','n_seeds'])
        for key,metrics in summaries.items():
            for name,v in metrics.items():writer.writerow([key,name,json.dumps(v['mean']),json.dumps(v['sd']),v['n_seeds']])
    pairs=[('R1_in_E1','R0_in_E1'),('R4_in_E2','R0_in_E2'),('R2_in_E1','R1_in_E1'),('R2_in_E1','R3_in_E1'),
           ('R5_in_E2','R4_in_E2'),('R5_in_E2','R6_in_E2'),('R2_in_E2','R5_in_E2'),('R1_in_E2','R4_in_E2')]
    diffs={}
    for seed,arms in results.items():
        diffs[seed]={}
        for left,right in pairs:
            if left not in arms or right not in arms:continue
            diffs[seed][left+'_minus_'+right]={k:(np.asarray(v)-np.asarray(arms[right][k])).tolist()
                for k,v in arms[left].items() if v is not None and arms[right].get(k) is not None and k not in ('users','episodes')}
    save(root/'paired_seed_differences.json',dict(per_seed=diffs,summary=seed_summary(diffs)))
    if figures:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(2,2,figsize=(12,8))
        for j,env in enumerate(('E1','E2')):
            names=['R0','R1','R2','R3'] if env=='E1' else ['R0','R4','R5','R6']
            names=[n for n in names if n+'_in_'+env in summaries]
            for i,metric in enumerate(('feedback_advantage','mean_steps')):
                values=[summaries[n+'_in_'+env][metric] for n in names]
                axes[i,j].bar(names,[v['mean'] for v in values],yerr=[v['sd'] or 0 for v in values],capsize=3)
                axes[i,j].set(title=env+' same-environment evaluation',ylabel=metric)
        fig.suptitle('Seven-arm experiment: mean and SD across seeds');fig.tight_layout();fig.savefig(root/'behavior.png',dpi=160);plt.close(fig)
        fig,axes=plt.subplots(1,2,figsize=(12,4))
        for seed in results:
            for arm in ('R0','R1','R2','R4','R5'):
                path=root/f'seed_{seed}/{arm}/history.json'
                if not path.exists():continue
                history=json.loads(path.read_text())
                axes[0].plot([h['epoch'] for h in history],[h['validation']['mean_discounted_return'] for h in history],label=f'{seed}/{arm}')
                axes[1].plot([h['epoch'] for h in history],[h['train_feedback_rate'] for h in history])
        axes[0].set(xlabel='Epoch',ylabel='Validation discounted return');axes[1].set(xlabel='Epoch',ylabel='Training feedback rate')
        axes[0].legend(fontsize=6,ncol=3);fig.tight_layout();fig.savefig(root/'learning_curves.png',dpi=160);plt.close(fig)


def analysis_figures(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    groups=json.loads((root/'A_groups/results.json').read_text())['results']['test']
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for dim,(name,ax) in enumerate(zip(('high_bias','extreme_bias'),axes)):
        points=[]
        for i,label in enumerate(('negative','zero','positive')):
            row=groups[name]['bins'][label]
            if not row['users']:continue
            point=row['scores'][dim];lo,hi=row['score_ci95'][dim]
            ax.errorbar(i,point,yerr=[[max(0,point-lo)],[max(0,hi-point)]],fmt='o',capsize=4)
            points.append((i,point))
        if points:ax.plot(*zip(*points),alpha=.5)
        ax.set(title=name,xlabel='Self-reported contrast',ylabel='Behavioral log enrichment contrast',xticks=range(3),xticklabels=['negative','zero','positive'])
    fig.suptitle('Test-user group associations: paired-user bootstrap 95% intervals');fig.tight_layout();fig.savefig(root/'group_associations.png',dpi=160);plt.close(fig)
    individual=json.loads((root/'B_individual/results.json').read_text())
    with (root/'B_individual/users_strength_5.csv').open() as f:
        users=[r for r in csv.DictReader(f) if r['split']=='test']
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for dim,(qcol,bcol,name) in enumerate([('q_high','behavior_high','high_bias'),('q_extreme','behavior_extreme','extreme_bias')]):
        axes[dim].scatter([float(r[qcol]) for r in users],[float(r[bcol]) for r in users],alpha=.2,s=12)
        rho=individual['results']['5.0']['test']['all'][name]['spearman']
        axes[dim].set(xlabel='Questionnaire contrast',ylabel='Behavioral log enrichment contrast',
                      title=name+'; Spearman='+('undefined' if rho is None else f'{rho:.3f}'))
    fig.suptitle('Individual associations: primary shrinkage 5; noisy behavioral proxies')
    fig.tight_layout();fig.savefig(root/'individual_associations.png',dpi=160);plt.close(fig)
    pred=json.loads((root/'C_prediction/summary.json').read_text());names=list(pred)
    fig,ax=plt.subplots(figsize=(9,4));ax.bar(names,[pred[n]['record_nll']['mean'] for n in names],
        yerr=[pred[n]['record_nll']['sd'] or 0 for n in names],capsize=3)
    ax.set(ylabel='Held-out record NLL (lower is better)',title='Conditional record prediction: mean and seed SD')
    ax.tick_params(axis='x',labelrotation=20);fig.tight_layout();fig.savefig(root/'record_prediction.png',dpi=160);plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('--kind',choices=['rl','analysis'],required=True)
    a=p.parse_args()
    if a.kind=='rl':rl_report(a.root,True)
    else:analysis_figures(a.root)
    print(f'Completed report: {a.root}')
