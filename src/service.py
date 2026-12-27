"""Phase 5 service layer: the logic behind the HTTP API.

Kept separate from FastAPI on purpose, so the same code can be
tested without a web server and reused from a command line.
The classifier is trained once, on the training split only, when
the service starts. Every prediction is logged to a small SQLite
database with its latency, so there is a record of what was served.
"""

import hashlib
import json
import sqlite3
import time
from pathlib import Path

import numpy as np

from .agent import Agent
from .generator import CLASSES, FEATURE_NAMES, data_hash, features, generate
from .models import Softmax, group_split
from .retrieval import Index, answer, load_passages


# Backend-specific model identity: /model must never label an ONNX
# MLP with the softmax version (or vice versa).
MODEL_IDENTITIES = {
    "numpy": {"model_version": "softmax-phase1-seed20261227",
              "model_family": "numpy softmax (Phase 1)",
              "dataset_version": "historical split, seed 20261227",
              "preprocessing_version": "window-features-v1"},
    "onnx_fp32": {"model_version": "mlp-phase2-onnx-fp32",
                  "model_family": "PyTorch MLP 40-64-9, ONNX FP32 (Phase 2)",
                  "dataset_version": "historical split, seed 20261227",
                  "preprocessing_version": "window-features-v1 + scaler in model"},
    "onnx_int8": {"model_version": "mlp-phase2-onnx-int8-dynamic",
                  "model_family": "PyTorch MLP 40-64-9, ONNX dynamic INT8 (Phase 2)",
                  "dataset_version": "historical split, seed 20261227",
                  "preprocessing_version": "window-features-v1 + scaler in model"},
}
MODEL_VERSION = MODEL_IDENTITIES["numpy"]["model_version"]  # back-compat
LOG_PATH = Path("data/predictions.db")
BACKENDS = ("numpy", "onnx_fp32", "onnx_int8")
ONNX_PATHS = {"onnx_fp32": Path("models/mlp_fp32.onnx"),
              "onnx_int8": Path("models/mlp_int8.onnx")}
# Window features come from traces clipped to [-0.2, 1.6], so means,
# p95 and max sit in that range, std below ~1 and slope within
# [-1.8, 1.8]. Anything far outside is not a plausible feature row;
# rejecting it also stops overflow turning into NaN confidence.
MAX_FEATURE_ABS = 10.0


class Service:
    """Trains the model once and answers prediction requests."""

    def __init__(self, log_path=LOG_PATH, backend="numpy"):
        if backend not in BACKENDS:
            raise ValueError(f"unknown backend {backend!r}; "
                             f"choose one of {BACKENDS}")
        self.backend = backend
        self.session = None
        self.artifact_path = None
        self.artifact_hash = None
        if backend in ONNX_PATHS:
            # Load once at startup and fail loudly if the artifact is
            # missing: /model must never advertise an ONNX backend
            # that is not actually loaded, and there is no silent
            # fallback to numpy.
            path = ONNX_PATHS[backend]
            if not path.exists():
                raise ValueError(
                    f"backend model missing: {path}; "
                    "run python3 -m src.evaluate_phase2")
            import onnxruntime as ort
            self.session = ort.InferenceSession(
                str(path), providers=["CPUExecutionProvider"])
            self.artifact_path = str(path)
            self.artifact_hash = hashlib.sha256(
                path.read_bytes()).hexdigest()
        self.identity = MODEL_IDENTITIES[backend]
        traces, labels, groups = generate()
        feature_rows = features(traces)
        train_rows, _ = group_split(labels, groups)

        self.classifier = Softmax().fit(
            feature_rows[train_rows], labels[train_rows])
        self.data_hash = data_hash(traces, labels)
        self.n_train = int(len(train_rows))
        # Training feature averages, kept for the drift check.
        self.train_feature_mean = feature_rows[train_rows].mean(axis=0)
        self.train_feature_std = feature_rows[train_rows].std(axis=0) + 1e-9
        self.index = Index(load_passages())
        self.agent = Agent(index=self.index)
        self.log_path = Path(log_path)
        self._open_log()

    def _open_log(self):
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(self.log_path), check_same_thread=False)
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS predictions ("
            "id INTEGER PRIMARY KEY, created_at REAL, "
            "predicted_class TEXT, confidence REAL, latency_ms REAL)")
        self.db.commit()

    def health(self):
        return {
            "status": "ok",
            "ready": True,
            "backend": self.backend,
            "model_version": self.identity["model_version"],
            "classes": CLASSES,
        }

    def model_card(self):
        """What a recruiter or reviewer needs to know about the model."""
        return {
            "model_version": self.identity["model_version"],
            "model_family": self.identity["model_family"],
            "dataset_version": self.identity["dataset_version"],
            "model_type": self.backend,
            "backend": self.backend,
            "precision": {"numpy": "float64", "onnx_fp32": "fp32",
                          "onnx_int8": "int8-dynamic"}[self.backend],
            "backend_loaded": True,
            "artifact_path": self.artifact_path,
            "artifact_hash_sha256": self.artifact_hash,
            "preprocessing_version": self.identity["preprocessing_version"],
            "static_int8_rtl_backend": "not a deployed backend; see "
                                       "docs/INT8_ACCELERATOR.md",
            "http_writes": "disabled; local CLI confirmation only",
            "training_data": "synthetic traces, seed 20261227",
            "data_hash_sha256": self.data_hash,
            "n_train": self.n_train,
            "features": FEATURE_NAMES,
            "classes": CLASSES,
            "limits": "Synthetic data only. Not real hardware, "
                      "not production, no GPU serving claim.",
        }

    def predict(self, feature_row):
        """Classify one row of 40 window features."""
        if len(feature_row) != len(FEATURE_NAMES):
            raise ValueError(
                f"expected {len(FEATURE_NAMES)} features, "
                f"got {len(feature_row)}")
        values = np.array(feature_row, dtype=float)
        if not np.all(np.isfinite(values)):
            raise ValueError("features must be finite numbers")
        if np.max(np.abs(values)) > MAX_FEATURE_ABS:
            raise ValueError(
                "features outside plausible window-statistic range "
                f"(abs <= {MAX_FEATURE_ABS}); rejected, not logged")

        start = time.perf_counter()
        row = np.array([feature_row], dtype=float)
        probabilities = np.asarray(
            self._backend_probabilities(row)[0], dtype=float)
        if (probabilities.shape != (len(CLASSES),)
                or not np.all(np.isfinite(probabilities))
                or probabilities.min() < 0.0
                or probabilities.max() > 1.0
                or abs(float(probabilities.sum()) - 1.0) > 1e-6):
            raise ValueError("model produced invalid probabilities; "
                             "prediction rejected, not logged")
        best = int(probabilities.argmax())
        latency_ms = (time.perf_counter() - start) * 1000

        probability_by_class = {}
        for i, name in enumerate(CLASSES):
            probability_by_class[name] = round(float(probabilities[i]), 4)

        result = {
            "predicted_class": CLASSES[best],
            "confidence": round(float(probabilities[best]), 4),
            "probabilities": probability_by_class,
            "model_version": self.identity["model_version"],
            "backend": self.backend,
            "latency_ms": round(latency_ms, 3),
            "drift": self.drift(feature_row),
        }
        self.db.execute(
            "INSERT INTO predictions "
            "(created_at, predicted_class, confidence, latency_ms) "
            "VALUES (?, ?, ?, ?)",
            (time.time(), result["predicted_class"],
             result["confidence"], result["latency_ms"]))
        self.db.commit()
        return result

    def _backend_probabilities(self, row):
        if self.backend == "numpy":
            return self.classifier.predict_proba(row)
        # Session was created and the artifact hashed at startup.
        scores = self.session.run(
            None, {"features": row.astype("float32")})[0]
        scores = scores - scores.max(axis=1, keepdims=True)
        exp = np.exp(scores); return exp / exp.sum(axis=1, keepdims=True)

    def drift(self, feature_row):
        """How far this row sits from the training averages.

        A simple z-score check: if live inputs drift far from what
        the model trained on, predictions should be trusted less.
        """
        z_scores = np.abs(
            (np.array(feature_row, dtype=float)
             - self.train_feature_mean) / self.train_feature_std)
        if not np.all(np.isfinite(z_scores)):
            raise ValueError("drift check produced non-finite values")
        return {
            "max_abs_z": round(float(z_scores.max()), 3),
            "mean_abs_z": round(float(z_scores.mean()), 3),
            "flagged": bool(z_scores.max() > 6.0),
        }

    def ask(self, question):
        return answer(question, index=self.index)

    def run_agent(self, request, approve=False, reports_dir="reports"):
        # HTTP callers cannot approve their own write: writes are
        # disabled on this path whatever approve says.
        return self.agent.run(request, approve=False, allow_write=False,
                              reports_dir=reports_dir)

    def recorded_metrics(self):
        """Headline numbers from every recorded phase run."""
        metrics = {}
        for name in ("metrics", "metrics_phase2", "metrics_phase3",
                     "metrics_phase4", "metrics_phase5"):
            path = Path("data") / (name + ".json")
            if path.exists():
                metrics[name] = json.loads(path.read_text(encoding="utf-8"))
        return metrics

    def prediction_count(self):
        row = self.db.execute("SELECT COUNT(*) FROM predictions").fetchone()
        return int(row[0])
