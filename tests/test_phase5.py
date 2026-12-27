"""Phase 5 tests: service logic always, HTTP API when FastAPI exists."""

import tempfile
import unittest
from pathlib import Path

from src.generator import features, generate
from src.service import Service


class TestService(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.service = Service(
            log_path=Path(cls.folder.name) / "predictions.db")
        traces, labels, _ = generate()
        cls.feature_rows = features(traces)
        cls.labels = labels

    def test_health_and_model_card(self):
        self.assertEqual(self.service.health()["status"], "ok")
        card = self.service.model_card()
        self.assertEqual(len(card["features"]), 40)
        self.assertEqual(len(card["data_hash_sha256"]), 64)

    def test_predict_returns_probabilities_that_sum_to_one(self):
        result = self.service.predict(self.feature_rows[0].tolist())
        total = sum(result["probabilities"].values())
        self.assertAlmostEqual(total, 1.0, places=3)
        self.assertIn(result["predicted_class"],
                      result["probabilities"])

    def test_bad_inputs_are_rejected(self):
        with self.assertRaises(ValueError):
            self.service.predict([0.0] * 39)
        with self.assertRaises(ValueError):
            self.service.predict([float("inf")] * 40)

    def test_drift_flag_fires_far_from_training_data(self):
        far = (self.service.train_feature_mean
               + 20 * self.service.train_feature_std).tolist()
        self.assertTrue(self.service.predict(far)["drift"]["flagged"])

    def test_predictions_are_logged(self):
        before = self.service.prediction_count()
        self.service.predict(self.feature_rows[1].tolist())
        self.assertEqual(self.service.prediction_count(), before + 1)

    def test_ask_and_agent_through_service(self):
        answer = self.service.ask("why is the FIFO nearly full?")
        self.assertFalse(answer["refused"])
        result = self.service.run_agent("show recorded metrics")
        self.assertEqual(result["status"], "done")


try:
    from fastapi.testclient import TestClient
    from src.api import app
    HAVE_FASTAPI = True
except ImportError:
    HAVE_FASTAPI = False


@unittest.skipUnless(HAVE_FASTAPI, "fastapi not installed")
class TestApi(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_health_endpoint(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "ok")

    def test_predict_endpoint_and_validation(self):
        traces, _, _ = generate()
        row = features(traces)[0].tolist()
        response = self.client.post("/predict", json={"features": row})
        self.assertEqual(response.status_code, 200)
        self.assertIn("predicted_class", response.json())
        bad = self.client.post("/predict", json={"features": [0.0]})
        self.assertEqual(bad.status_code, 422)

    def test_ask_agent_metrics_endpoints(self):
        ask = self.client.post(
            "/ask", json={"question": "why is the FIFO nearly full?"})
        self.assertEqual(ask.status_code, 200)
        self.assertFalse(ask.json()["refused"])
        agent = self.client.post(
            "/agent", json={"request": "show recorded metrics"})
        self.assertEqual(agent.json()["status"], "done")
        metrics = self.client.get("/metrics")
        self.assertIn("metrics", metrics.json())


if __name__ == "__main__":
    unittest.main()
