"""Phase 5 run: score the serving layer, not just the model.

Checks the held-out traces through the service, measures latency,
confirms bad inputs are rejected, and confirms the drift flag
fires on inputs far from the training data.
"""

import json
import tempfile
import time
from pathlib import Path

import numpy as np

from .generator import features, generate
from .models import group_split
from .service import Service


def evaluate():
    traces, labels, groups = generate()
    feature_rows = features(traces)
    _, test_rows = group_split(labels, groups)

    with tempfile.TemporaryDirectory() as folder:
        service = Service(log_path=Path(folder) / "predictions.db")

        latencies = []
        correct = 0
        for row in test_rows:
            start = time.perf_counter()
            result = service.predict(feature_rows[row].tolist())
            latencies.append((time.perf_counter() - start) * 1000)
            from .generator import CLASSES
            if CLASSES.index(result["predicted_class"]) == labels[row]:
                correct += 1

        # Bad inputs must be rejected, not silently classified.
        rejected = 0
        for bad in ([0.0] * 39, [float("nan")] * 40):
            try:
                service.predict(bad)
            except ValueError:
                rejected += 1

        # Inputs far from training data must trip the drift flag.
        far_away = (service.train_feature_mean
                    + 20 * service.train_feature_std).tolist()
        drift_flagged = service.predict(far_away)["drift"]["flagged"]

        logged = service.prediction_count()

    latencies = np.array(latencies)
    return {
        "n_test": int(len(test_rows)),
        "accuracy_through_service": round(correct / len(test_rows), 4),
        "latency_ms_median": round(float(np.median(latencies)), 3),
        "latency_ms_p95": round(float(np.percentile(latencies, 95)), 3),
        "bad_inputs_rejected": rejected,
        "bad_inputs_total": 2,
        "drift_flagged_on_far_inputs": bool(drift_flagged),
        "predictions_logged_to_sqlite": logged,
        "note": "Local CPU serving of a tiny model. Latency is a "
                "sanity check, not a production benchmark.",
    }


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
