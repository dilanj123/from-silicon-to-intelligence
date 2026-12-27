"""Train the MLP on the v2 train split, quantise it statically,
and score the integer model on the frozen v2 test split.

Calibration uses training rows only. Writes data/metrics_int8.json.
No speed claim: this measures accuracy cost of INT8, nothing else.
"""

import json
from pathlib import Path

import numpy as np

from .dataset_v2 import generate_grouped, split_by_run
from .generator import features
from .int8_reference import build_int8_mlp
from .pytorch_mlp import predict_with_torch, train_mlp


def run():
    traces, labels, runs, _workloads = generate_grouped()
    rows = features(traces).astype(np.float32)
    train, _val, test = split_by_run(labels, runs)

    model, _loss = train_mlp(rows[train], labels[train])
    mean = model.feature_mean.numpy()
    std = model.feature_std.numpy()
    train_scaled = (rows[train] - mean) / std
    test_scaled = (rows[test] - mean) / std

    int8_model, scales = build_int8_mlp(model, train_scaled)
    int8_pred, _scores = int8_model.predict(test_scaled)
    float_pred = predict_with_torch(model, rows[test])

    result = {
        "spec": "static symmetric INT8, power-of-two scales, "
                "INT32 accumulator, round-half-away-from-zero, saturate",
        "calibration": "training split only",
        "n_train": int(len(train)),
        "n_test_frozen": int(len(test)),
        "float_mlp_accuracy": round(float((float_pred == labels[test]).mean()), 4),
        "int8_accuracy": round(float((int8_pred == labels[test]).mean()), 4),
        "prediction_agreement": round(float((int8_pred == float_pred).mean()), 4),
        "scales": scales,
        "logical_weight_bytes_int8": int(int8_model.weights1.size
                                  + int8_model.weights2.size),
        "logical_weight_bytes_fp32": int(4 * (int8_model.weights1.size
                                       + int8_model.weights2.size)),
        "limits": [
            "synthetic generator-defined classes",
            "accuracy only; no latency or speedup measured",
            "tiny model: accelerator overhead likely dominates",
            "logical packed weight bytes excl biases/scales; not measured memory",
            "static INT8 (v2 split) is distinct from Phase 2 dynamic ONNX INT8",
        ],
    }
    return result


if __name__ == "__main__":
    metrics = run()
    out = Path(__file__).resolve().parent.parent / "data" / "metrics_int8.json"
    out.write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))
