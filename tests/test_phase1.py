import unittest, numpy as np
from src.generator import generate, features, data_hash, CLASSES, CHANNELS
from src.models import rule_baseline, Softmax, group_split, metrics
from src.evaluate import run

class Phase1(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X, cls.y, cls.g = generate(n_per_class=40)
    def test_shapes_and_classes(self):
        self.assertEqual(self.X.shape, (360, 64, len(CHANNELS)))
        self.assertEqual(sorted(set(self.y.tolist())), list(range(len(CLASSES))))
    def test_reproducible_hash(self):
        X2, y2, _ = generate(n_per_class=40)
        self.assertEqual(data_hash(self.X, self.y), data_hash(X2, y2))
    def test_different_seed_differs(self):
        X2, y2, _ = generate(n_per_class=40, seed=1)
        self.assertNotEqual(data_hash(self.X, self.y), data_hash(X2, y2))
    def test_group_split_disjoint_and_stratified(self):
        tr, te = group_split(self.y, self.g)
        self.assertFalse(set(self.g[tr]) & set(self.g[te]))
        self.assertEqual(len(tr) + len(te), len(self.y))
        for c in range(len(CLASSES)):
            self.assertGreater((self.y[te] == c).sum(), 0)
    def test_features_no_nan(self):
        F = features(self.X)
        self.assertEqual(F.shape[0], len(self.y)); self.assertTrue(np.isfinite(F).all())
    def test_scaler_train_only(self):
        F = features(self.X); tr, te = group_split(self.y, self.g)
        clf = Softmax().fit(F[tr], self.y[tr], epochs=5)
        np.testing.assert_allclose(clf.mu, F[tr].mean(0))
        self.assertFalse(np.allclose(clf.mu, F.mean(0)))
    def test_rule_beats_chance(self):
        tr, te = group_split(self.y, self.g)
        acc = (rule_baseline(self.X[te]) == self.y[te]).mean()
        self.assertGreater(acc, 1/len(CLASSES))
    def test_classifier_beats_rule_full(self):
        r = run()
        self.assertGreater(r["softmax_classifier"]["accuracy"], r["rule_baseline"]["accuracy"])
        self.assertGreater(r["softmax_classifier"]["macro_f1"], 0.8)
    def test_benign_shift_negative_control(self):
        r = run()
        self.assertLessEqual(r["benign_shift_false_fault_rate"], 0.1)
    def test_metrics_confusion_sums(self):
        r = run(); cm = r["softmax_classifier"]["confusion"]
        self.assertEqual(sum(sum(row) for row in cm), r["test"])

if __name__ == "__main__":
    unittest.main()
