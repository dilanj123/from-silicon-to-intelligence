"""Run the Phase 2 experiment: PyTorch MLP, ONNX FP32, ONNX INT8.

Same data, same split and same features as Phase 1. Writes the ONNX
models to models/ and prints the metrics as JSON. CPU only.
"""

import json
import os
import platform
import statistics
import time

import numpy as np
import onnxruntime as ort

from .generator import CLASSES, data_hash, features, generate
from .models import group_split, metrics
from .pytorch_mlp import export_onnx, predict_with_torch, quantise_int8, train_mlp

FP32_PATH = "models/mlp_fp32.onnx"
INT8_PATH = "models/mlp_int8.onnx"


def predict_with_onnx(path, feature_rows):
    """Run an ONNX model on CPU and return class numbers and scores."""
    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    inputs = {"features": feature_rows.astype(np.float32)}
    scores = session.run(None, inputs)[0]
    return scores.argmax(axis=1), scores


def median_latency_ms(path, feature_rows, repeats=50):
    """Median time for one forward pass over the whole test batch.

    The model is tiny, so this measures ONNX Runtime overhead as much
    as arithmetic. Treat it as a CPU sanity check, not a benchmark
    claim about INT8 speed in general.
    """
    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    inputs = {"features": feature_rows.astype(np.float32)}

    for _ in range(5):
        session.run(None, inputs)

    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        session.run(None, inputs)
        times.append((time.perf_counter() - start) * 1000)

    return round(statistics.median(times), 3)


def false_fault_rate(labels, predictions):
    """How often a benign workload shift is reported as a fault."""
    benign_shift = CLASSES.index("benign_shift")
    fault_classes = set(range(2, len(CLASSES)))

    false_faults = 0
    total = 0
    for true_label, predicted_label in zip(labels, predictions):
        if true_label == benign_shift:
            total += 1
            if predicted_label in fault_classes:
                false_faults += 1

    if total == 0:
        return 0.0
    return round(false_faults / total, 4)


def run():
    # 1. Same synthetic data, features and split as Phase 1.
    traces, labels, groups = generate()
    feature_rows = features(traces).astype(np.float32)
    train_rows, test_rows = group_split(labels, groups)
    test_labels = labels[test_rows]

    # 2. Train the PyTorch MLP on the training rows only.
    model, final_loss = train_mlp(feature_rows[train_rows],
                                  labels[train_rows])
    torch_predictions = predict_with_torch(model, feature_rows[test_rows])

    # 3. Export to ONNX (FP32), then make the INT8 copy.
    os.makedirs("models", exist_ok=True)
    export_onnx(model, feature_rows.shape[1], FP32_PATH)
    quantise_int8(FP32_PATH, INT8_PATH)

    # 4. Score both ONNX models on the held-out test rows, on CPU.
    fp32_predictions, fp32_scores = predict_with_onnx(
        FP32_PATH, feature_rows[test_rows])
    int8_predictions, int8_scores = predict_with_onnx(
        INT8_PATH, feature_rows[test_rows])

    result = {
        "seed": 20261227,
        "n": int(len(labels)),
        "train": int(len(train_rows)),
        "test": int(len(test_rows)),
        "classes": CLASSES,
        "data_sha256": data_hash(traces, labels),
        "device": "CPU only (" + platform.machine() + ")",
        "model": "MLP 40 -> 64 -> 9, ReLU, Adam, 200 epochs, full batch",
        "final_train_loss": round(final_loss, 4),
        "phase1_softmax_for_reference": {
            "accuracy": 0.9519,
            "macro_f1": 0.9516,
            "note": "from data/metrics.json, same split and features",
        },
        "pytorch_mlp": metrics(test_labels, torch_predictions),
        "onnx_fp32": metrics(test_labels, fp32_predictions),
        "onnx_int8_dynamic": metrics(test_labels, int8_predictions),
        "benign_shift_false_fault_rate_int8":
            false_fault_rate(test_labels, int8_predictions),
        "fp32_int8_prediction_agreement":
            round(float((fp32_predictions == int8_predictions).mean()), 4),
        "fp32_int8_max_score_difference":
            round(float(np.abs(fp32_scores - int8_scores).max()), 4),
        "model_size_bytes": {
            "fp32": os.path.getsize(FP32_PATH),
            "int8": os.path.getsize(INT8_PATH),
        },
        "median_latency_ms_per_test_batch_cpu": {
            "batch_size": int(len(test_rows)),
            "fp32": median_latency_ms(FP32_PATH, feature_rows[test_rows]),
            "int8": median_latency_ms(INT8_PATH, feature_rows[test_rows]),
            "note": "tiny model; mostly runtime overhead, CPU only",
        },
        "leakage_controls": [
            "same group-disjoint split as Phase 1",
            "scaler fitted on train only, stored inside the ONNX model",
            "features are window aggregates, no injection parameters",
            "hyperparameters fixed in code, not tuned on the test set",
        ],
        "limits": [
            "synthetic data; accuracy proves the pipeline, not real hardware",
            "dynamic INT8 quantisation, CPU only; no GPU claim",
            "latency is a sanity check on a tiny model, not a benchmark",
        ],
    }
    return result


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
