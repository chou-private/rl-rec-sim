import unittest

import numpy as np

from experiments.yahoo_sparse_em.readout_metrics import evaluate_readouts, paired_mae


class ReadoutMetricsTests(unittest.TestCase):
    def test_lower_median_and_hand_calculated_user_errors(self):
        # For both users the model assigns half the mass to 1 and half to 5.
        # The lower median is 1 and expectation is 3. The final row has all
        # its probability mass on its correct label (4).
        rows = np.array([[1, 7, 0], [0, 8, 4], [0, 4, 3]])
        p = np.array([[.5, 0, 0, 0, .5], [.5, 0, 0, 0, .5], [0, 0, 0, 1, 0]])
        scored = evaluate_readouts(rows, p, [42, 31])
        e, e_users = scored["expectation"]
        m, m_users = scored["median"]
        self.assertEqual(e["mae"], 4 / 3)
        self.assertEqual(m["mae"], 4 / 3)
        self.assertEqual(m["predicted_one_star_fraction"], 2 / 3)
        self.assertEqual(m["median_star_counts"], [2, 0, 0, 1, 0])
        self.assertEqual([u["mae"] for u in e_users], [1, 2])
        self.assertEqual([u["mae"] for u in m_users], [2, 0])
        self.assertEqual([u["original_user_id"] for u in e_users], [42, 31])

    def test_half_mass_uses_float64_row_total_and_preserves_selection_rule(self):
        rows = np.array([[0, 7, 0], [1, 9, 1]])
        # Row 0 sums to slightly less than one in float32. Row 1 has just
        # under half its mass on 1 star; using a tolerance on the CDF would
        # incorrectly turn it into a tie.
        p = np.array([[.49999994, 0, 0, 0, .49999994],
                      [.4999998, .5000002, 0, 0, 0]], dtype=np.float32)
        scored = evaluate_readouts(rows, p)
        self.assertEqual(scored["median"][0]["mae"], 0)
        expected = np.mean(np.abs(p @ np.arange(1, 6) - (rows[:, 2] + 1)))
        self.assertEqual(scored["expectation"][0]["mae"], expected)
        with self.assertRaisesRegex(ValueError, "Invalid five-star"):
            evaluate_readouts(rows, p / 2)

    def test_pairing_requires_same_targets_and_correct_sign(self):
        rows = np.array([[1, 7, 0], [0, 8, 0]])
        p = np.tile([.75, 0, 0, 0, .25], (2, 1))
        scored = evaluate_readouts(rows, p)
        e, m = scored["expectation"][1], scored["median"][1]
        self.assertEqual(paired_mae(m, e[::-1], reps=4),
                         {"difference": -1., "ci95": [-1., -1.], "users": 2})
        rows[0, 2] = 3
        changed = evaluate_readouts(rows, p)["expectation"][1]
        with self.assertRaisesRegex(ValueError, "matching"):
            paired_mae(m, changed)


if __name__ == "__main__":
    unittest.main()
