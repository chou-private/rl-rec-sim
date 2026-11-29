import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments.yahoo_sparse_em.readout import check_replay, load_validation_rows


class ReadoutReplayTests(unittest.TestCase):
    def test_random_rows_use_only_validation_users_and_original_id_mapping(self):
        original_ids = np.array([10, 21, 37, 45])
        validation_ids = np.array([37, 10])
        with tempfile.TemporaryDirectory() as td:
            raw = Path(td) / "random.txt"
            # Deliberately interleave pools and reverse song order. Every
            # user has a distinct rating, so misidentifying a user is visible.
            records = [(user, song, star)
                       for song in range(20, 10, -1)
                       for user, star in ((21, 4), (10, 1), (45, 3), (37, 5))]
            np.savetxt(raw, records, fmt="%d")
            scored = load_validation_rows(raw, validation_ids, original_ids)
            expected = [(local, song, star) for local, star in ((0, 4), (1, 0))
                        for song in range(10, 20)]
            np.testing.assert_array_equal(scored, expected)
            # Omitting even a single real validation rating invalidates
            # replay rather than silently changing the common evaluation set.
            np.savetxt(raw, records[:-1], fmt="%d")
            with self.assertRaises(ValueError):
                load_validation_rows(raw, validation_ids, original_ids)

    def test_replay_checks_selected_epoch_mae(self):
        path = Path("seed_2022/k_1/own/best.pt")
        self.assertAlmostEqual(check_replay(.85 + 1e-7, .85, path), 1e-7)
        for measured in (.851, float("nan")):
            with self.subTest(measured=measured), self.assertRaises(ValueError):
                check_replay(measured, .85, path)


if __name__ == "__main__":
    unittest.main()
