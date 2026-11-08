import tempfile
import unittest
from pathlib import Path

import numpy as np

from adaptive_restart.forecaster import (Forecaster, auroc, build_examples, decision_positions,
                                         group_kfold, label_vector)

from tests.helpers import make_traj, small_protocol


class LabelTests(unittest.TestCase):
    def test_grid_end_and_masked_labels(self):
        protocol = small_protocol()
        horizons = (0, 512, 1024, 2048)
        ended = make_traj(protocol, think_len=1300, ended=True, correct_from=1000)
        y, m = label_vector(ended, 512, horizons)
        # 512 -> grid 512 (wrong); 1024 -> grid (right); 1536, 2560 -> past </think> -> end probe (right)
        self.assertEqual(y.tolist(), [0, 1, 1, 1])
        self.assertEqual(m.tolist(), [1, 1, 1, 1])
        cut = make_traj(protocol, think_len=2048, ended=False, correct_from=1024)
        y, m = label_vector(cut, 1536, horizons)
        self.assertEqual(m.tolist(), [1, 1, 0, 0])          # nothing beyond the truncated trace
        self.assertEqual(y[:2].tolist(), [1, 1])

    def test_decision_positions(self):
        protocol = small_protocol()
        self.assertEqual(decision_positions(make_traj(protocol, think_len=1300, ended=True, correct_from=0),
                                            protocol), [512, 1024])
        self.assertEqual(decision_positions(make_traj(protocol, think_len=1024, ended=True, correct_from=0),
                                            protocol), [512])
        self.assertEqual(decision_positions(make_traj(protocol, think_len=2048, ended=False, correct_from=0),
                                            protocol, limit=1983), [512, 1024, 1536])

    def test_build_examples_groups_by_problem(self):
        protocol = small_protocol()
        trajs = [make_traj(protocol, think_len=2048, ended=False, correct_from=1024, uid=u, j=j)
                 for u in ("a", "b") for j in range(2)]
        X, Y, M, groups, meta = build_examples(trajs, protocol)
        self.assertEqual(X.shape[0], 4 * 4)
        self.assertEqual(set(groups.tolist()), {"a", "b"})
        self.assertEqual(Y.shape, M.shape)


class ModelTests(unittest.TestCase):
    def synthetic(self, n=600, seed=0):
        rng = np.random.default_rng(seed)
        X = rng.normal(size=(n, 3))
        logits = np.stack([2 * X[:, 0], 2 * X[:, 0] + 1, X[:, 1]], 1)
        Y = (rng.random((n, 3)) < 1 / (1 + np.exp(-logits))).astype(float)
        return X, Y, np.ones_like(Y)

    def test_learns_and_round_trips(self):
        X, Y, M = self.synthetic()
        for hidden in (0, 16):
            with self.subTest(hidden=hidden):
                model = Forecaster(horizons=(0, 512, 1024), hidden=hidden, steps=600).fit(X, Y, M)
                pred = model.predict(X)
                self.assertGreater(auroc(pred[:, 0], Y[:, 0] > 0.5), 0.8)
                with tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp) / "m.json"
                    model.save(path)
                    np.testing.assert_allclose(Forecaster.load(path).predict(X), pred)

    def test_masked_labels_do_not_matter(self):
        X, Y, M = self.synthetic(n=200)
        M[:, 2] = 0.0
        a = Forecaster(horizons=(0, 512, 1024), steps=200).fit(X, Y, M)
        Y2 = Y.copy()
        Y2[:, 2] = 1 - Y2[:, 2]
        b = Forecaster(horizons=(0, 512, 1024), steps=200).fit(X, Y2, M)
        np.testing.assert_allclose(a.predict(X)[:, :2], b.predict(X)[:, :2])

    def test_auroc_and_group_folds(self):
        self.assertEqual(auroc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]), 1.0)
        self.assertEqual(auroc([0.5, 0.5, 0.5, 0.5], [0, 1, 0, 1]), 0.5)
        self.assertIsNone(auroc([0.1, 0.2], [1, 1]))
        groups = np.array(["a", "a", "b", "c", "c", "d"])
        for train, val in group_kfold(groups, k=3):
            self.assertFalse(set(groups[train]) & set(groups[val]))


if __name__ == "__main__":
    unittest.main()
