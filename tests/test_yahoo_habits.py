import copy
import unittest
from types import SimpleNamespace
from pathlib import Path
import tempfile
import numpy as np
import torch

from experiments.yahoo_selective.analysis import patterns
from experiments.yahoo_em.data import questionnaire_groups,estimate_propensities,propensity_table
from experiments.yahoo_habits.data import section23,donors,priors,smooth,questionnaire_scores,behavior_scores
from experiments.yahoo_habits.predict import prediction_inputs,fit_predictor
from experiments.yahoo_habits.statistics import correlation,paired_mean
from experiments.yahoo_habits.rl import HabitSession,profile_inputs,action_metrics,evaluate,summary,train
from experiments.yahoo_habits.probes import visibility_states,probe_policy


class Draws:
    def __init__(self,values):self.values=iter(values)
    def random(self,n):return np.array(next(self.values))


class HabitsTests(unittest.TestCase):
    def setUp(self):
        self.args=SimpleNamespace(k=2,tau=2,horizon=5,gamma=.9,eval_repeats=2,device='cpu',probe_steps=3,
                    hidden=8,capacity=32,epochs=2,steps=12,warmup=4,batch=4)
        self.p=np.full((6,5,5),.2,np.float32)
        self.emb={'user':np.zeros((6,2),np.float32),'item':np.arange(10,dtype=np.float32).reshape(5,2)}
        self.pools={'calibration':np.array([0,1,2]),'validation':np.array([3,4]),'test':np.array([5])}
        self.data={'ids':np.arange(1,7),'pools':self.pools}
        self.table=np.full((6,5),.5)
        self.profile=np.tile(np.arange(5)/5,(6,1)).astype(np.float32)

    def session(self,draws,table=None):
        table=self.table if table is None else table
        return HabitSession(self.p,table,self.emb,0,Draws(draws),self.profile,self.args,action_metrics(self.p,table,2))

    def test_float_boundary_and_original_groups_are_distinct(self):
        q=np.array([[4,4,5,4,4],[5,5,4,5,5],[4,4,4,5,5],[5,5,5,5,5]])
        self.assertEqual(patterns(q).tolist(),[4,2,0,3])
        np.testing.assert_array_equal(patterns(q),patterns(q*2))
        full=np.c_[np.ones(4),q,np.ones(4)]
        self.assertEqual(questionnaire_groups(full).tolist(),[4,1,2,0])

    def test_section23_exact_half_global_half_original_group(self):
        ratings=np.tile(np.array([0,1,2,3,4,-1,-1,-1,-1,-1]),(6,1))
        ratings[0,5]=4
        random=np.array([[u,i,i%5] for u in range(6) for i in range(10)])
        d=dict(ratings=ratings,random_rows=random,groups=np.array([0,1,2,3,4,0]),
               pools={'calibration':np.arange(5),'validation':np.array([],int),'test':np.array([5])})
        mu,audit=section23(d)
        glob,grp,_=estimate_propensities(ratings,random,d['groups'],np.arange(5))
        np.testing.assert_allclose(mu,((glob+grp)/2)[d['groups']])
        # Hand-computed global rating-5 count=6, random marginal=.2, 5 users x 10 items.
        self.assertAlmostEqual(glob[4],.6)
        self.assertEqual(audit['eta'],.5)
        changed=copy.deepcopy(d);changed['random_rows'][changed['random_rows'][:,0]==5,2]=0;changed['ratings'][5,:]=4
        np.testing.assert_array_equal(section23(changed)[0],mu)

    def test_independent_priors_ignore_heldout_histories(self):
        a=np.arange(30).reshape(6,5)+1;r=np.ones((6,5))*2
        before=priors(a,r,self.pools['calibration'])
        a[5]=100;r[5]=99
        after=priors(a,r,self.pools['calibration'])
        for x,y in zip(before,after):np.testing.assert_array_equal(x,y)

    def test_behavior_corrects_preference_composition(self):
        a=np.array([[.1,.1,.2,.2,.4]])
        np.testing.assert_allclose(behavior_scores(a,a),0)
        q=np.array([[1,1,1,5,5],[5,5,1,5,5]])
        self.assertEqual(questionnaire_scores(q).tolist(),[[4.,2.],[0.,4.]])
        self.assertIsNone(correlation(np.ones(5),np.arange(5)))

    def test_shuffle_stays_within_split_and_keeps_vectors(self):
        mapping=donors(self.pools,6,9)
        for ix in self.pools.values():self.assertEqual(sorted(mapping[ix].tolist()),ix.tolist())
        tables={'E0':np.ones((6,5)),'E1':np.arange(30).reshape(6,5)/30,'E2':np.arange(30).reshape(6,5)/1000+.001}
        inputs,m=profile_inputs(tables,self.pools,9)
        for arm in ['R0','R1','R4']:np.testing.assert_array_equal(inputs[arm],0)
        np.testing.assert_allclose(inputs['R2'],tables['E1'])
        np.testing.assert_allclose(inputs['R6'],tables['E2'][m])
        self.assertLess(inputs['R5'].max(),.04) # no per-user max normalization or probability inflation

    def test_hidden_rating_and_streak_not_in_state(self):
        a=self.session([[0,.5],[.21,.5]],np.zeros((6,5)))
        b=self.session([[.9,.5],[.9,.5]],np.zeros((6,5)))
        for action in (0,1):
            a.step(action);b.step(action);np.testing.assert_array_equal(a.state(),b.state())
        self.assertTrue(a.done);self.assertFalse(b.done)
        np.testing.assert_array_equal(a.state()[-5:],self.profile[0])

    def test_discount_and_remaining_candidate_reference(self):
        p=self.p.copy();p[0,0]=[0,0,0,0,1];p[0,1]=[0,0,1,0,0]
        table=np.ones((6,5));table[0,4]=.8
        e=HabitSession(p,table,self.emb,0,Draws([[.5,.1],[.5,.1]]),self.profile,self.args,action_metrics(p,table,2))
        initial=action_metrics(p,table,2)['feedback'][0]
        e.step(0);e.step(1);r=e.result()
        self.assertAlmostEqual(r['discounted_return'],7.7)
        self.assertAlmostEqual(r['reference_feedback'][0],initial.mean())
        self.assertAlmostEqual(r['reference_feedback'][1],initial[1:].mean())
        self.assertAlmostEqual(r['reward'],8)

    def test_visibility_intervention_changes_only_two_observation_slots(self):
        e=self.session([[.9,.1]]);e.step(0);factual=e.state()
        a,b=visibility_states(factual,5)
        np.testing.assert_array_equal(a[-5:],b[-5:]);np.testing.assert_array_equal(a[:-7],b[:-7])
        np.testing.assert_array_equal(a[-7:-5],[0,0]);np.testing.assert_array_equal(b[-7:-5],[5,1])
        np.testing.assert_array_equal(e.state(),factual)

    def test_e3_keeps_questionnaire_input_in_estimated_environment(self):
        class Spy(torch.nn.Module):
            def __init__(self):super().__init__();self.states=[]
            def forward(self,x):self.states.append(x.numpy().copy());return torch.arange(5,dtype=torch.float32).expand(len(x),5)
        policy=Spy();table=np.full((6,5),.001)
        rows=evaluate(policy,np.array([0]),self.data,self.p,table,self.emb,self.profile,self.args,2022,2,action_metrics(self.p,table,2))
        for state in policy.states:np.testing.assert_array_equal(state[0,-5:],self.profile[0])
        self.assertEqual(len(rows),2)

    def test_prediction_heldout_targets_cannot_change_training(self):
        random=np.ones((6,5))*2;active=np.arange(30).reshape(6,5)+1;q=np.arange(30).reshape(6,5)/30
        p,base=prediction_inputs(active,random,self.pools['calibration'],10)
        first,sel=fit_predictor(q,p,active,self.pools,base,42,8,4)
        changed=active.copy();changed[5]=150
        pp,bb=prediction_inputs(changed,random,self.pools['calibration'],10)
        np.testing.assert_array_equal(p,pp);np.testing.assert_array_equal(base,bb)
        second,sel2=fit_predictor(q,pp,changed,self.pools,bb,42,8,4)
        self.assertEqual(sel,sel2)
        for k,v in first.state_dict().items():torch.testing.assert_close(v,second.state_dict()[k],rtol=0,atol=0)

    def test_predictor_can_learn_synthetic_questionnaire_signal(self):
        n=40;q=np.zeros((n,5));q[::2,0]=1;q[1::2,0]=-1
        p=np.ones((n,5))*.2;counts=np.ones((n,5))*10;counts[::2,4]=90;counts[1::2,0]=90
        pools={'calibration':np.arange(24),'validation':np.arange(24,32),'test':np.arange(32,40)}
        base=counts[:24].sum(0)/(1000*p[:24].sum(0))
        _,own=fit_predictor(q,p,counts,pools,base,42,100,30)
        _,zero=fit_predictor(np.zeros_like(q),p,counts,pools,base,42,100,30)
        self.assertLess(own['validation_nll'],zero['validation_nll']-.005)

    def test_probes_preserve_history_and_mark_supported_observations(self):
        class SimplePolicy(torch.nn.Module):
            def forward(self,x):return torch.arange(5,dtype=torch.float32).expand(len(x),5)
        tables={'E0':np.ones((6,5)),'E1':self.table,'E2':self.table/10}
        inputs,_=profile_inputs(tables,self.pools,5)
        result=probe_policy(SimplePolicy(),'R2',np.array([0,1]),self.data,self.p,tables,self.emb,inputs,self.args,2022)
        self.assertGreater(result['summary']['profile_own_to_donor']['contexts'],0)
        self.assertEqual(result['summary']['profile_own_to_donor']['switched'],0)
        self.assertGreater(result['summary']['rating_hidden_to_shown_supported']['contexts'],0)
        result=probe_policy(SimplePolicy(),'R0',np.array([0]),self.data,self.p,tables,self.emb,inputs,self.args,2022)
        self.assertEqual(result['summary']['rating_hidden_to_shown_supported']['contexts'],0)
        self.assertEqual(result['summary']['profile_own_to_donor']['contexts'],0)

    def test_missing_original_group_fails_before_estimation(self):
        with self.assertRaisesRegex(ValueError,'all five'):
            section23({'groups':np.zeros(6,int),'pools':self.pools})

    def test_correlation_and_user_bootstrap_handle_no_variation(self):
        from experiments.yahoo_habits.statistics import bootstrap_correlation
        report=bootstrap_correlation(np.ones(4),np.arange(4),np.random.default_rng(1),10)
        self.assertIsNone(report['spearman']);self.assertIsNone(report['ci95'])
        # A constant paired improvement has a degenerate, exact interval.
        report=paired_mean([2,3,4],[1,2,3],np.random.default_rng(1),10)
        self.assertEqual(report['mean'],1);self.assertEqual(report['ci95'],[1.,1.])

    def test_training_selection_ignores_test_simulator(self):
        import json
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)
            for name,p in [('a',self.p.copy()),('b',self.p.copy())]:
                if name=='b':p[5]=[1,0,0,0,0]
                train(path/name,'R2',self.args,11,self.data,p,self.table,self.emb,self.profile,action_metrics(p,self.table,2),self.pools)
            self.assertEqual(json.loads((path/'a/selection.json').read_text()),json.loads((path/'b/selection.json').read_text()))
            ca=torch.load(path/'a/best.pt',weights_only=True);cb=torch.load(path/'b/best.pt',weights_only=True)
            for key,v in ca['state_dict'].items():torch.testing.assert_close(v,cb['state_dict'][key],rtol=0,atol=0)


if __name__=='__main__':unittest.main()
