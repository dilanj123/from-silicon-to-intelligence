"""Tests for Phase 2: PyTorch MLP, ONNX export, INT8 quantisation.

These need the Phase 2 dependencies (torch, onnx, onnxruntime).
If they are not installed the whole file is skipped, so the Phase 1
tests still run with numpy alone.
"""

import os
import tempfile
import unittest

import numpy as np

try:
    import torch  # noqa: F401
    import onnxruntime  # noqa: F401
    HAVE_PHASE2_DEPS = True
except ImportError:
    HAVE_PHASE2_DEPS = False

from src.generator import CLASSES, features, generate
from src.models import group_split


@unittest.skipUnless(HAVE_PHASE2_DEPS, "torch/onnxruntime not installed")
class Phase2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from src.evaluate_phase2 import predict_with_onnx
        from src.pytorch_mlp import export_onnx, quantise_int8, train_mlp

        cls.predict_with_onnx = staticmethod(predict_with_onnx)

        traces, labels, groups = generate()
        cls.feature_rows = features(traces).astype(np.float32)
        cls.labels = labels
        cls.train_rows, cls.test_rows = group_split(labels, groups)

        cls.model, cls.final_loss = train_mlp(
            cls.feature_rows[cls.train_rows], labels[cls.train_rows])

        cls.tmp = tempfile.TemporaryDirectory()
        cls.fp32_path = os.path.join(cls.tmp.name, "mlp_fp32.onnx")
        cls.int8_path = os.path.join(cls.tmp.name, "mlp_int8.onnx")
        export_onnx(cls.model, cls.feature_rows.shape[1], cls.fp32_path)
        quantise_int8(cls.fp32_path, cls.int8_path)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_scaler_fitted_on_train_only(self):
        train_mean = self.feature_rows[self.train_rows].mean(axis=0)
        np.testing.assert_allclose(
            self.model.feature_mean.numpy(), train_mean, rtol=1e-5)
        self.assertFalse(np.allclose(
            self.model.feature_mean.numpy(),
            self.feature_rows.mean(axis=0)))

    def test_training_reduces_loss_and_beats_chance(self):
        from src.pytorch_mlp import predict_with_torch

        self.assertLess(self.final_loss, 0.1)
        predictions = predict_with_torch(
            self.model, self.feature_rows[self.test_rows])
        accuracy = (predictions == self.labels[self.test_rows]).mean()
        self.assertGreater(accuracy, 0.85)
        self.assertGreater(accuracy, 1 / len(CLASSES))

    def test_onnx_fp32_matches_torch(self):
        from src.pytorch_mlp import predict_with_torch

        torch_predictions = predict_with_torch(
            self.model, self.feature_rows[self.test_rows])
        onnx_predictions, scores = self.predict_with_onnx(
            self.fp32_path, self.feature_rows[self.test_rows])

        self.assertEqual(scores.shape,
                         (len(self.test_rows), len(CLASSES)))
        np.testing.assert_array_equal(onnx_predictions, torch_predictions)

    def test_int8_is_smaller_and_agrees(self):
        self.assertLess(os.path.getsize(self.int8_path),
                        os.path.getsize(self.fp32_path))

        fp32_predictions, _ = self.predict_with_onnx(
            self.fp32_path, self.feature_rows[self.test_rows])
        int8_predictions, _ = self.predict_with_onnx(
            self.int8_path, self.feature_rows[self.test_rows])

        agreement = (fp32_predictions == int8_predictions).mean()
        self.assertGreaterEqual(agreement, 0.98)

        int8_accuracy = (
            int8_predictions == self.labels[self.test_rows]).mean()
        self.assertGreater(int8_accuracy, 0.85)

    def test_int8_graph_really_quantised(self):
        import onnx

        graph = onnx.load(self.int8_path).graph
        node_types = [node.op_type for node in graph.node]
        quantised = [t for t in node_types
                     if "Quantize" in t or "Integer" in t]
        self.assertTrue(quantised,
                        "no quantisation nodes in INT8 graph: " + str(node_types))

    def test_single_row_input(self):
        # Dynamic batch axis: one row in, one row of scores out.
        predictions, scores = self.predict_with_onnx(
            self.int8_path, self.feature_rows[self.test_rows[:1]])
        self.assertEqual(scores.shape, (1, len(CLASSES)))
        self.assertEqual(len(predictions), 1)


if __name__ == "__main__":
    unittest.main()
