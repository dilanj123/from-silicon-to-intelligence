"""Tests for Phase 1: reproducibility, leakage controls, negative control."""

import unittest

import numpy as np

from src.evaluate import run
from src.generator import CHANNELS, CLASSES, data_hash, features, generate
from src.models import Softmax, group_split, rule_baseline


class Phase1(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.traces, cls.labels, cls.groups = generate(n_per_class=40)

    def test_shapes_and_classes(self):
        self.assertEqual(self.traces.shape, (360, 64, len(CHANNELS)))
        self.assertEqual(sorted(set(self.labels.tolist())), list(range(len(CLASSES))))

    def test_reproducible_hash(self):
        traces2, labels2, _ = generate(n_per_class=40)
        self.assertEqual(data_hash(self.traces, self.labels),
                         data_hash(traces2, labels2))

    def test_different_seed_differs(self):
        traces2, labels2, _ = generate(n_per_class=40, seed=1)
        self.assertNotEqual(data_hash(self.traces, self.labels),
                            data_hash(traces2, labels2))

    def test_group_split_disjoint_and_stratified(self):
        train_rows, test_rows = group_split(self.labels, self.groups)

        # No group on both sides, and every trace is used once.
        self.assertFalse(set(self.groups[train_rows]) & set(self.groups[test_rows]))
        self.assertEqual(len(train_rows) + len(test_rows), len(self.labels))

        # Every class appears in the test set.
        for class_number in range(len(CLASSES)):
            self.assertGreater((self.labels[test_rows] == class_number).sum(), 0)

    def test_features_no_nan(self):
        feature_rows = features(self.traces)
        self.assertEqual(feature_rows.shape[0], len(self.labels))
        self.assertTrue(np.isfinite(feature_rows).all())

    def test_scaler_train_only(self):
        feature_rows = features(self.traces)
        train_rows, _ = group_split(self.labels, self.groups)

        classifier = Softmax().fit(feature_rows[train_rows],
                                   self.labels[train_rows], epochs=5)

        # The scaler must match the training rows, not all rows.
        np.testing.assert_allclose(classifier.feature_mean,
                                   feature_rows[train_rows].mean(axis=0))
        self.assertFalse(np.allclose(classifier.feature_mean,
                                     feature_rows.mean(axis=0)))

    def test_rule_beats_chance(self):
        _, test_rows = group_split(self.labels, self.groups)
        predictions = rule_baseline(self.traces[test_rows])
        accuracy = (predictions == self.labels[test_rows]).mean()
        self.assertGreater(accuracy, 1 / len(CLASSES))

    def test_classifier_beats_rule_full(self):
        result = run()
        self.assertGreater(result["softmax_classifier"]["accuracy"],
                           result["rule_baseline"]["accuracy"])
        self.assertGreater(result["softmax_classifier"]["macro_f1"], 0.8)

    def test_benign_shift_negative_control(self):
        result = run()
        self.assertLessEqual(result["benign_shift_false_fault_rate"], 0.1)

    def test_metrics_confusion_sums(self):
        result = run()
        confusion = result["softmax_classifier"]["confusion"]
        total = sum(sum(row) for row in confusion)
        self.assertEqual(total, result["test"])


if __name__ == "__main__":
    unittest.main()
