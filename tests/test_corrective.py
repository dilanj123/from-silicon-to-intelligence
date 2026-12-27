"""Corrective-increment tests, including audit-defect regressions."""
import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.dataset_v2 import check_disjoint, generate_grouped, split_by_run
from src.service import Service


def folder_snapshot(folder):
    """{name: (hash, mtime_ns)} for every file under folder."""
    folder = Path(folder)
    if not folder.exists():
        return {}
    snapshot = {}
    for path in sorted(folder.rglob("*")):
        if path.is_file():
            snapshot[str(path.relative_to(folder))] = (
                hashlib.sha256(path.read_bytes()).hexdigest(),
                path.stat().st_mtime_ns)
    return snapshot


class Corrective(unittest.TestCase):
    def test_real_groups_and_leakage_fails(self):
        _, labels, runs, _ = generate_grouped(
            runs_per_class_workload=3, traces_per_run=2)
        self.assertLess(len(np.unique(runs)), len(labels))
        train, val, test = split_by_run(labels, runs)
        check_disjoint(runs, (train, val, test))
        with self.assertRaises(ValueError):
            check_disjoint(runs, (train, train))

    def test_http_write_denied_even_approve_no_side_effects(self):
        # The audit found this test used to assert something that
        # could never fail. Now: a real reports folder with a
        # sentinel file must be byte- and mtime-identical after an
        # approve=true request through the service (HTTP) path.
        with tempfile.TemporaryDirectory() as folder:
            reports = Path(folder) / "reports"
            reports.mkdir()
            (reports / "keep.md").write_text("sentinel\n")
            before = folder_snapshot(reports)
            service = Service(log_path=Path(folder) / "x.db")
            out = service.run_agent(
                "show recorded metrics and save a report",
                approve=True, reports_dir=str(reports))
            self.assertEqual(out["status"], "needs_approval")
            self.assertEqual(folder_snapshot(reports), before)

    def test_api_write_denied_even_approve_no_side_effects(self):
        try:
            from fastapi.testclient import TestClient
            from src.api import app
        except ImportError:
            self.skipTest("fastapi not installed")
        before = folder_snapshot("reports")
        response = TestClient(app).post("/agent", json={
            "request": "show recorded metrics and save a report",
            "approve": True})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "needs_approval")
        self.assertEqual(folder_snapshot("reports"), before)

    @unittest.skipUnless(Path("models/mlp_int8.onnx").exists(),
                         "ONNX artifact not generated yet")
    def test_backend_card(self):
        with tempfile.TemporaryDirectory() as folder:
            service = Service(log_path=Path(folder) / "x.db",
                              backend="onnx_int8")
            card = service.model_card()
            self.assertEqual(card["backend"], "onnx_int8")
            self.assertTrue(card["backend_loaded"])
            self.assertEqual(len(card["artifact_hash_sha256"]), 64)
            self.assertEqual(
                card["http_writes"],
                "disabled; local CLI confirmation only")

    def test_unknown_backend_rejected_at_startup(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ValueError):
                Service(log_path=Path(folder) / "x.db",
                        backend="onnx_magic")

    def test_extreme_finite_input_rejected_not_logged(self):
        with tempfile.TemporaryDirectory() as folder:
            service = Service(log_path=Path(folder) / "x.db")
            before = service.prediction_count()
            with self.assertRaises(ValueError):
                service.predict([1e308] * 40)
            self.assertEqual(service.prediction_count(), before)


if __name__ == "__main__":
    unittest.main()
