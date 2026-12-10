"""Independently audit saved trajectories, input mappings and discounted model selection."""
import argparse
import json
from pathlib import Path
from collections import Counter
import numpy as np
from .data import save
from .rl import ARMS


def verify(root):
    config=json.loads((root/'config.json').read_text());args=config['args']
    pools=json.loads((root/'pools.json').read_text());evaluated=json.loads((root/'evaluated_pools.json').read_text())
    donor=json.loads((root/'donors.json').read_text());look={u:i for i,u in enumerate(donor['user_ids'])}
    for users in pools.values():
        assert sorted(donor['donor_user_ids'][look[u]] for u in users)==sorted(users),'Cross-pool shuffle'
    tables=np.load(root/'feedback_and_inputs.npz');n=len(tables['user_ids'])
    assert np.all((tables['E2']>0)&(tables['E2']<1)), 'Invalid raw E2 probability'
    for arm,(env,mode) in ARMS.items():
        source=np.zeros((n,5)) if mode=='zero' else tables[env]
        if mode=='shuffle':source=source[[look[u] for u in donor['donor_user_ids']]]
        np.testing.assert_allclose(tables[arm],source,atol=1e-7)
    counts=Counter()
    for seed in args['seeds']:
        out=root/f'seed_{seed}';initial=[]
        for arm in args['arms']:
            hist=json.loads((out/arm/'history.json').read_text());selected=json.loads((out/arm/'selection.json').read_text())
            assert len(hist)==args['epochs'] and hist[-1]['steps']==args['epochs']*args['steps']
            best=max(h['validation']['mean_discounted_return'] for h in hist)
            assert selected['validation_discounted_return']==best
            assert selected['epoch']==next(h['epoch'] for h in hist if h['validation']['mean_discounted_return']==best)
            assert hist[-1]['updates']>0;initial.append(selected['initial_sha256']);counts['trained_policies']+=1
        assert len(set(initial))==1,'Unequal arm initialization'
        results=json.loads((out/'results.json').read_text())
        for key,summary in results.items():
            rows=json.loads((out/f'{key}_test.json').read_text());env=key.split('_in_')[1];table=tables[env]
            seen=Counter()
            for r in rows:
                seen[(r['user_id'],r['replicate'])]+=1
                assert len(r['actions'])==len(set(r['actions']))==len(r['ratings'])==len(r['flags'])==r['steps']
                streak=0;reward=0;discounted=0
                for t,(star,flag) in enumerate(zip(r['ratings'],r['flags'])):
                    assert 1<=star<=5 and flag in (0,1)
                    probability=table[look[r['user_id']],star-1]
                    assert probability>0 or flag==0
                    assert probability<1 or flag==1
                    streak=streak+1 if star<=args['tau'] else 0
                    assert t==r['steps']-1 or streak<args['k']
                    reward+=star*flag;discounted+=args['gamma']**t*star*flag
                assert r['low_exit']==int(streak>=args['k'])
                assert r['silent_exit']==int(streak>=args['k'] and not any(r['flags'][-args['k']:]))
                assert r['low_exit'] or r['steps']==args['horizon']
                assert r['reward']==reward and r['true_total']==sum(r['ratings']) and r['feedback']==sum(r['flags'])
                assert np.isclose(discounted,r['discounted_return'],atol=1e-8)
                for name in ('expected_feedback','reference_feedback','expected_rating','low_risk'):assert len(r[name])==r['steps']
                counts['episodes']+=1;counts['steps']+=r['steps']
            expected={(u,j) for u in evaluated['test'] for j in range(args['eval_repeats'])}
            assert set(seen)==expected and set(seen.values())=={1}
            for metric,field in [('mean_return','reward'),('mean_discounted_return','discounted_return'),('mean_steps','steps')]:
                assert np.isclose(summary[metric],np.mean([r[field] for r in rows]),atol=1e-10)
            counts['evaluation_files']+=1
    result=dict(status='passed',**counts)
    save(root/'verification.json',result);print(result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);verify(p.parse_args().root)
