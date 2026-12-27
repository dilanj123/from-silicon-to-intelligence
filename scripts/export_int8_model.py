"""Export the trained static-INT8 MLP as a hashed JSON artifact.

Trains exactly as src/evaluate_int8.py does (v2 train split,
train-only calibration), then writes data/int8_model.json: integer
weights/biases, shifts, scales, feature scaler, and ALL 216
frozen-test samples (every class, not a convenient slice) with
their quantised inputs, hidden values, output scores and
predictions, so anyone can check parity without retraining.
The payload carries its own SHA256 (hash of the canonical JSON
without the hash field).

canonical_hash is dependency-free on purpose: verifying the
artifact must not require PyTorch. Training imports live inside
build_payload().

Run: python3 -m scripts.export_int8_model
"""

import hashlib
import json
from collections import Counter
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "data" / "int8_model.json"


def canonical_hash(payload):
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def build_payload():
    import numpy as np

    from src.dataset_v2 import generate_grouped, split_by_run
    from src.generator import CLASSES, features
    from src.int8_reference import build_int8_mlp, quantise, requantise
    from src.pytorch_mlp import train_mlp

    traces, labels, runs, _workloads = generate_grouped()
    rows = features(traces).astype(np.float32)
    train, _val, test = split_by_run(labels, runs)
    model, _loss = train_mlp(rows[train], labels[train])
    mean = model.feature_mean.numpy()
    std = model.feature_std.numpy()
    train_scaled = (rows[train] - mean) / std
    int8_model, scales = build_int8_mlp(model, train_scaled)

    # All frozen-test samples, in split order. The first 16 happen
    # to all be benign, which is why the earlier 16-sample parity
    # experiment was unrepresentative; do not slice this list.
    samples = []
    for position, index in enumerate(test):
        scaled = ((rows[index] - mean) / std).reshape(1, -1)
        inputs = quantise(scaled, int8_model.input_scale)
        pred, scores = int8_model.predict(scaled)
        hidden_acc = inputs @ int8_model.weights1.T + int8_model.bias1
        hidden = requantise(hidden_acc, int8_model.shift1, relu=True)
        samples.append({
            "test_position": position,
            "dataset_index": int(index),
            "run_id": int(runs[index]),
            "true_class": CLASSES[int(labels[index])],
            "quantised_inputs": inputs[0].astype(int).tolist(),
            "hidden": hidden[0].astype(int).tolist(),
            "scores": scores[0].astype(int).tolist(),
            "predicted_class": CLASSES[int(pred[0])],
        })

    payload = {
        "format": "static-int8-mlp-v1",
        "architecture": "40 -> 64 (ReLU) -> 9",
        "classes": CLASSES,
        "feature_mean": mean.astype(float).tolist(),
        "feature_std": std.astype(float).tolist(),
        "scales": scales,
        "shift1": int8_model.shift1,
        "shift2": int8_model.shift2,
        "weights1": int8_model.weights1.astype(int).tolist(),
        "bias1": int8_model.bias1.astype(int).tolist(),
        "weights2": int8_model.weights2.astype(int).tolist(),
        "bias2": int8_model.bias2.astype(int).tolist(),
        "logical_weight_bytes_int8": int(int8_model.weights1.size
                                         + int8_model.weights2.size),
        "sample_selection": "all frozen-test samples, split order, "
                            "no slicing or correctness filtering",
        "class_counts": dict(sorted(Counter(
            s["true_class"] for s in samples).items())),
        "samples": samples,
        "limits": "synthetic data; logical packed weight bytes, not "
                  "measured process memory; no speedup claim",
    }
    payload["payload_sha256"] = canonical_hash(payload)
    return payload


def main():
    payload = build_payload()
    OUT.write_text(json.dumps(payload, indent=1) + "\n")
    print(f"wrote {OUT} samples={len(payload['samples'])} "
          f"classes={payload['class_counts']} "
          f"sha256={payload['payload_sha256']}")


if __name__ == "__main__":
    main()
