import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch

from experiments.yahoo_selective.environment import Session, summarize
from experiments.yahoo_selective.analysis import feedback_tables, consistency, patterns
from experiments.yahoo_selective.run import aggregate, estimate
from experiments.yahoo_downstream.core import double_target


class Draws:
    def __init__(self, values): self.values=iter(values)
    def random(self,n): return np.array(next(self.values))


class SelectiveTests(unittest.TestCase):
    def setUp(self):
        self.p=np.ones((2,5,5))/5
        self.emb={'user':np.ones((2,2),np.float32),'item':np.arange(10,dtype=np.float32).reshape(5,2)}

    def env(self,table,draws,**kw):
        return Session(self.p,table,self.emb,0,Draws(draws),horizon=5,**kw)

    def test_hidden_low_ratings_terminate_without_state_leak(self):
        low=self.env(np.zeros((2,5)),[[0,.5],[.21,.5]])
        high=self.env(np.zeros((2,5)),[[.9,.5],[.9,.5]])
        for action in (0,1):
            low.step(action); high.step(action)
            np.testing.assert_array_equal(low.state(),high.state())
        self.assertTrue(low.done); self.assertFalse(high.done)
        self.assertEqual(low.result()['silent_exit'],1)
        self.assertEqual(low.result()['reward'],0)
        self.assertEqual(low.result()['true_total'],3)

    def test_streak_resets_and_seen_low_is_counted(self):
        e=self.env(np.ones((2,5)),[[.0,.5],[.9,.5],[.2,.5],[.0,.5]])
        for a in range(3): self.assertFalse(e.step(a)[1])
        self.assertTrue(e.step(3)[1]); self.assertEqual(e.result()['silent_exit'],0)
        self.assertEqual(e.result()['reward'],9)

    def test_observation_flags_and_order(self):
        e=self.env(np.ones((2,5)),[[0,.5],[.9,.5]])
        e.step(2); e.step(3)
        h=e.state()[2:].reshape(3,4)
        np.testing.assert_array_equal(h,[[0,0,0,0],[4,5,1,1],[6,7,5,1]])
        with self.assertRaises(ValueError): e.step(2)
        with self.assertRaises(ValueError): e.step(-1)

    def test_centered_reward_keeps_raw_observation(self):
        e=self.env(np.ones((2,5)),[[.0,.1],[.9,.1]],reward='centered')
        self.assertEqual(e.step(0)[0],-2)
        self.assertEqual(e.state()[-2],1)
        self.assertEqual(e.step(1)[0],2)
        self.assertEqual(e.result()['reward'],0)

    def test_horizon_and_no_repeat(self):
        e=self.env(np.zeros((2,5)),[[.9,.5]]*5)
        for a in range(5): _,done=e.step(a)
        self.assertTrue(done); self.assertEqual(e.result()['low_exit'],0)
        with self.assertRaises(ValueError): e.step(0)

    def test_calibration_heldout_does_not_change_scale(self):
        q=np.array([[1,2,3,4,5],[5,5,5,5,5]],float)
        mu=np.array([[.1,.2,.3,.4,.5],[.5,.4,.3,.2,.1]])
        marg=np.ones((2,5))/5
        a,aa=feedback_tables(q,mu,marg,np.array([0]),'probability')
        self.assertAlmostEqual(aa['rate_gap'],0,places=10)
        q[1]=1; mu[1]=.001; marg[1]=[1,0,0,0,0]
        b,bb=feedback_tables(q,mu,marg,np.array([0]),'probability')
        self.assertEqual(aa['alpha'],bb['alpha'])
        np.testing.assert_array_equal(a['E2'][0],b['E2'][0])

    def test_zero_full_and_deterministic_feedback(self):
        marg=np.ones((2,5))/5; mu=np.ones((2,5))
        for answer in (1,5):
            table,audit=feedback_tables(np.full((2,5),answer),mu,marg,np.array([0]),'probability')
            np.testing.assert_allclose(table['E2'],(answer-1)/4)
        table,audit=feedback_tables(np.array([[1,1,1,4,5]]*2),mu,marg,np.array([0]),'deterministic')
        self.assertEqual(audit['top_m'],0) # all tied -> 0 or all; 0 is closer to .4
        np.testing.assert_array_equal(table['E1'][0],[0,0,0,1,1])

    def test_constant_spearman_not_zero_and_other_not_flat(self):
        q=np.array([[3]*5,[5,4,1,4,5],[1,2,5,2,1]],float)
        self.assertEqual(patterns(q).tolist(),[3,2,4])
        with tempfile.TemporaryDirectory() as d:
            groups,report=consistency(q,q,np.arange(1,4),{'test':np.arange(3)},Path(d))
        self.assertEqual(report['all']['all']['undefined_spearman'],1)
        self.assertEqual(report['all']['all']['unresolved'],1)
        self.assertAlmostEqual(report['all']['all']['mean_spearman'],1)

    def test_terminal_target_and_mask(self):
        result=double_target(torch.tensor([[9.,2.],[1.,2.]]),torch.tensor([[5.,4.],[3.,6.]]),
                             torch.tensor([[False,False],[True,False]]),torch.tensor([1.,2.]),torch.tensor([True,False]),.9)
        torch.testing.assert_close(result,torch.tensor([1.,4.7]))

    def test_summary_denominators(self):
        e=self.env(np.zeros((2,5)),[[0,.5],[0,.5]])
        e.step(0);e.step(1)
        rows=[dict(user_id=1,**e.result())]*2
        s=summarize(rows,5)
        self.assertEqual(s['users'],1);self.assertEqual(s['episodes'],2)
        self.assertEqual(s['silent_given_low_exit'],1)
        self.assertEqual(s['rating_distribution'],[1.,0.,0.,0.,0.])
        self.assertEqual(s['coverage'],.4)

    def test_estimator_never_uses_heldout_random_ratings(self):
        with tempfile.TemporaryDirectory() as d:
            raw=Path(d); prefix='ydata-ymusic-rating-study-v1_0-'
            survey=np.full((5400,7),3,int); survey[:,6]=1; survey[0,0]=5
            active=np.array([[u,i,(u+i)%5+1] for u in range(1,5) for i in range(1,11)])
            random=active.copy()
            for name,values in [('survey-answers',survey),('train',active),('test',random)]:
                np.savetxt(raw/(prefix+name+'.txt'),values,fmt='%d')
            pools={'calibration':np.array([0,1]),'validation':np.array([2]),'test':np.array([3])}
            for source in ('q1','history'):
                random=active.copy()
                np.savetxt(raw/(prefix+'test.txt'),random,fmt='%d')
                args=SimpleNamespace(raw=raw,history_prior=20.,propensity_source=source)
                before=estimate(args,np.arange(1,5),pools,2022)
                random[random[:,0]>2,2]=5
                np.savetxt(raw/(prefix+'test.txt'),random,fmt='%d')
                after=estimate(args,np.arange(1,5),pools,2022)
                np.testing.assert_array_equal(before[1],after[1])
                np.testing.assert_array_equal(before[2],after[2])

    def test_report_preserves_strata_and_seed_differences(self):
        import json
        from experiments.yahoo_selective.report import write_report
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            results={str(seed):{arm:{'all':{'users':3,'mean_return':v},'consistent':{'users':0}}
                for arm,v in [('raw_E0_in_E1',1),('raw_E1_in_E1',3+seed)]} for seed in (1,2)}
            (root/'results.json').write_text(json.dumps(results))
            self.assertGreater(write_report(root),0)
            delta=json.loads((root/'paired_seed_differences.json').read_text())
            rows=delta['raw_E1_in_E1 minus raw_E0_in_E1']
            value=next(r for r in rows if r['metric']=='mean_return')
            self.assertEqual(value['mean'],3.5)
            self.assertEqual(value['n_seeds'],2)

    def test_seed_sd_not_user_pseudoreplication(self):
        result=aggregate({'1':{'a':{'all':{'mean_return':1}}},'2':{'a':{'all':{'mean_return':3}}}})
        self.assertEqual(result['a']['mean_return']['mean'],2)
        self.assertAlmostEqual(result['a']['mean_return']['sd'],np.sqrt(2))


if __name__=='__main__': unittest.main()
