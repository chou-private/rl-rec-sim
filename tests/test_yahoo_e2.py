import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from experiments.yahoo_e2.design import build_design, standardized, NEW_ARMS
from experiments.yahoo_e2.run import probes, checkpoint, parse_args, source_manifest, validate_model_audit
from experiments.yahoo_habits.rl import HabitSession, action_metrics, evaluate
from experiments.yahoo_habits.data import save
from experiments.yahoo_downstream.core import QNetwork


class E2Tests(unittest.TestCase):
    def setUp(self):
        self.pools = {'calibration': np.arange(4), 'validation': np.array([4, 5]), 'test': np.array([6, 7])}
        self.p = np.full((8, 7, 5), .2, np.float32)
        self.tables = {'E0': np.ones((8, 5)),
            'E1': np.tile([0., .25, .5, .75, 1.], (8, 1)),
            'E2': np.arange(40).reshape(8, 5) / 1000 + .01}
        self.args = SimpleNamespace(k=2, tau=2, horizon=5, gamma=.9, eval_repeats=2, device='cpu', probe_steps=3)
        self.emb = {'user': np.zeros((8, 2), np.float32), 'item': np.zeros((7, 2), np.float32)}
        self.data = {'ids': np.arange(1, 9), 'pools': self.pools}

    def design(self, p=None, tables=None):
        return build_design(self.tables if tables is None else tables, self.pools,
                            self.p if p is None else p, 4., 20261209)

    def test_scales_without_clipping_and_preserves_source(self):
        original = copy.deepcopy(self.tables)
        tables, inputs, mapping, audit = self.design()
        for k in original:
            np.testing.assert_array_equal(self.tables[k], original[k])
        np.testing.assert_allclose(tables['E2_scaled'] / tables['E2'], 4)
        np.testing.assert_allclose(inputs['R8'], tables['E2_scaled'])
        np.testing.assert_allclose(inputs['R9'], tables['E2_scaled'][mapping])
        for arm in ('R7', 'R10'):
            np.testing.assert_array_equal(inputs[arm], 0)
        self.assertEqual(audit['assumed_constant_exposure'], .25)

    def test_density_matching_uses_calibration_frozen_preferences(self):
        p = self.p.copy(); p[:4] = [0, 0, 0, 0, 1]
        tables, _, _, audit = self.design(p)
        expected = 4 * self.tables['E2'][:4, 4].mean()
        self.assertAlmostEqual(audit['matched_coefficient'], expected)
        self.assertAlmostEqual(audit['calibration_reference']['E1_matched'], expected)
        changed = p.copy(); changed[4:] = [1, 0, 0, 0, 0]
        changed_tables = copy.deepcopy(self.tables); changed_tables['E1'][4:] = .05
        changed_tables['E2'][4:] = .15
        _, _, _, other = self.design(changed, changed_tables)
        self.assertEqual(audit['matched_coefficient'], other['matched_coefficient'])
        self.assertEqual(audit['standardization'], other['standardization'])

    def test_standardized_inputs_do_not_change_raw_environment(self):
        tables, inputs, mapping, audit = self.design()
        np.testing.assert_array_equal(tables['E2'], self.tables['E2'])
        np.testing.assert_allclose(inputs['R11'][:4].mean(0), 0, atol=1e-7)
        np.testing.assert_allclose(inputs['R11'][:4].std(0), 1, atol=1e-7)
        np.testing.assert_array_equal(inputs['R12'], inputs['R11'][mapping])
        for pool in self.pools.values():
            self.assertEqual(sorted(mapping[pool].tolist()), pool.tolist())
        zscaled, _ = standardized(tables['E2_scaled'], self.pools['calibration'])
        np.testing.assert_allclose(zscaled, inputs['R11'], atol=1e-6)

    def test_constant_columns_are_finite_without_heldout_fitting(self):
        x = np.ones((8, 5)) * .02; x[6, 0] = .04
        z, audit = standardized(x, np.arange(4))
        np.testing.assert_array_equal(z[:4], 0)
        self.assertTrue(all(audit['constant_columns']))
        self.assertAlmostEqual(z[6, 0], .02)

    def test_invalid_scales_fail_instead_of_clipping(self):
        for alpha in [0, -1, np.nan, np.inf, 100]:
            with self.assertRaises(ValueError):
                build_design(self.tables, self.pools, self.p, alpha, 1)
        tables = copy.deepcopy(self.tables); tables['E1'][:] = 0
        with self.assertRaisesRegex(ValueError, 'zero questionnaire'):
            self.design(tables=tables)
        tables['E1'][:4] = .001; tables['E1'][4:] = 1
        with self.assertRaisesRegex(ValueError, 'clipping'):
            self.design(tables=tables)

    def test_profile_encoding_cannot_change_fixed_action_rewards_or_termination(self):
        tables, profiles, _, _ = self.design()
        sessions = [HabitSession(self.p, tables['E2'], self.emb, 6, np.random.default_rng(8),
                    profiles[arm], self.args, action_metrics(self.p, tables['E2'], 2)) for arm in ('R4', 'R5', 'R11')]
        for a in range(5):
            for session in sessions:
                if not session.done: session.step(a)
        self.assertEqual(sessions[0].result(), sessions[1].result())
        self.assertEqual(sessions[0].result(), sessions[2].result())
        np.testing.assert_array_equal(sessions[0].state()[:-5], sessions[2].state()[:-5])

    def test_cross_environment_keeps_standardized_training_input(self):
        class Spy(torch.nn.Module):
            def __init__(self): super().__init__(); self.states = []
            def forward(self, x):
                self.states.append(x.numpy().copy())
                return torch.arange(7, dtype=torch.float32).expand(len(x), 7)
        tables, profiles, _, _ = self.design(); policy = Spy()
        evaluate(policy, np.array([6]), self.data, self.p, tables['E2_scaled'], self.emb,
                 profiles['R11'], self.args, 2022, 2, action_metrics(self.p, tables['E2_scaled'], 2))
        for state in policy.states:
            np.testing.assert_array_equal(state[0, -5:], profiles['R11'][6])

    def test_probe_changes_only_profile_with_same_history(self):
        class Spy(torch.nn.Module):
            def __init__(self): super().__init__(); self.states = []
            def forward(self, x):
                self.states.append(x.numpy().copy())
                return torch.arange(7, dtype=torch.float32).expand(len(x), 7)
        tables, profiles, mapping, _ = self.design(); policy = Spy()
        result = probes(policy, 'R11', np.array([6]), self.data, self.p, tables,
                        self.emb, profiles, mapping, self.args, 2022)
        np.testing.assert_array_equal(policy.states[0][0, :-5], policy.states[1][0, :-5])
        np.testing.assert_array_equal(policy.states[1][0, -5:], profiles['R11'][mapping[6]])
        self.assertGreater(result['summary']['profile_own_to_donor']['contexts'], 0)

    def test_missing_checkpoints_fail_before_training(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError, 'Missing original artifact'):
                source_manifest(Path(d), [2022])

    def test_checkpoint_architecture_and_model_identity_checks(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'best.pt'; model = QNetwork(10, 7, 8)
            torch.save(dict(state_dict=model.state_dict(), state_dim=10, n_items=7, hidden=8), p)
            checkpoint(p, 'cpu', 10, 7, 8)
            with self.assertRaisesRegex(ValueError, 'dimensions'):
                checkpoint(p, 'cpu', 11, 7, 8)
        validate_model_audit({'/a/best.pt': '1', '/a/splits.json': '2'}, {'/b/best.pt': '1', '/b/splits.json': '2'})
        with self.assertRaisesRegex(ValueError, 'hashes differ'):
            validate_model_audit({'/a/best.pt': '1'}, {'/b/best.pt': '2'})

    def test_cli_inherits_budget_and_rejects_smoke_formal_mix(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            save(p / 'config.json', {'args': dict(smoke=True, arms=[f'R{i}' for i in range(7)],
                preflight_only=False, seeds=[2022], epochs=2, steps=12, hidden=8)})
            argv = ['--em-root', d, '--base-root', d, '--output', str(p / 'out')]
            with self.assertRaises(SystemExit): parse_args(argv)
            args = parse_args(argv + ['--smoke'])
            self.assertEqual((args.epochs, args.steps, args.hidden), (2, 12, 8))
            self.assertEqual(args.arms, list(NEW_ARMS))


if __name__ == '__main__':
    unittest.main()
