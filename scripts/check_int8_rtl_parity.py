"""Layer-wise trained-model arithmetic parity through the RTL primitive.

Software-orchestrated simulation: for each exported sample (all 216
frozen-test samples, 24 per class), every
hidden neuron (64, width 40) and output neuron (9, width 64) is run
as one int8_dot4 dot product in Icarus, using the actual trained
weights and activations from data/int8_model.json. Hidden values,
output scores and final predictions must match the Python integer
reference exactly. Second-layer inputs are the reference hidden
activations (asserted identical to the RTL hidden outputs), so this
is layer-wise arithmetic verification, not an implemented inter-layer
data path. This is NOT an autonomous full-MLP hardware accelerator
(no sequencer/memory/host interface) and makes no performance claim.

Run from repo root: python3 -m scripts.check_int8_rtl_parity
Needs iverilog/vvp on PATH or IVERILOG/VVP set.
Writes data/metrics_int8_rtl_parity.json.
"""

import json
import os
from collections import Counter

from scripts.export_int8_model import canonical_hash
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def neuron_lines(model):
    """(lines, expected) for every neuron of every sample."""
    lines, meta = [], []
    for s, sample in enumerate(model["samples"]):
        for neuron in range(64):
            a = sample["quantised_inputs"]
            b = model["weights1"][neuron]
            want = sample["hidden"][neuron]
            lines.append((40, model["bias1"][neuron], model["shift1"], 1,
                          want, a, b))
            meta.append((s, "hidden", neuron))
        for neuron in range(9):
            a = sample["hidden"]
            b = model["weights2"][neuron]
            want = sample["scores"][neuron]
            lines.append((64, model["bias2"][neuron], model["shift2"], 0,
                          want, a, b))
            meta.append((s, "score", neuron))
    return lines, meta


def main():
    model = json.loads((ROOT / "data" / "int8_model.json").read_text())
    # The runner itself verifies the artifact: a tampered model file
    # must fail here, not just in the Python test suite.
    payload = {k: v for k, v in model.items() if k != "payload_sha256"}
    if canonical_hash(payload) != model.get("payload_sha256"):
        raise SystemExit("FAIL: int8_model.json payload hash mismatch")
    lines, _meta = neuron_lines(model)
    with tempfile.TemporaryDirectory() as tmp:
        vec = Path(tmp) / "model_vectors.txt"
        text = [str(len(lines))]
        for n, bias, shift, relu, want, a, b in lines:
            pairs = " ".join(f"{x} {y}" for x, y in zip(a, b))
            text.append(f"{n} {bias} {shift} {relu} {want} {pairs}")
        vec.write_text("\n".join(text) + "\n")
        iverilog = os.environ.get("IVERILOG", "iverilog")
        vvp = os.environ.get("VVP", "vvp")
        subprocess.run([iverilog, "-g2012", "-o", f"{tmp}/tb",
                        "rtl/int8_dot4.sv", "rtl/tb_int8_dot4.sv"],
                       cwd=ROOT, check=True)
        done = subprocess.run([vvp, f"{tmp}/tb", f"+vectors={vec}"],
                              cwd=ROOT, check=True, capture_output=True,
                              text=True)
    assert "INT8_DOT4_PASS" in done.stdout, done.stdout
    samples = model["samples"]
    # Predictions must be the argmax of the exact scores.
    for sample in samples:
        best = max(range(9), key=lambda i: sample["scores"][i])
        assert model["classes"][best] == sample["predicted_class"]
    result = {
        "method": "software-orchestrated, layer-wise RTL simulation "
                  "(Icarus), one int8_dot4 dot product per neuron; "
                  "second-layer inputs are reference hidden values "
                  "asserted identical to RTL hidden outputs",
        "model_payload_sha256": model["payload_sha256"],
        "model_hash_verified_by_runner": True,
        "samples": len(samples),
        "sample_selection": model.get("sample_selection"),
        "class_counts": dict(sorted(Counter(
            s["true_class"] for s in samples).items())),
        "sample_test_positions": [s["test_position"] for s in samples],
        "hidden_neurons_per_sample": 64,
        "output_neurons_per_sample": 9,
        "hidden_comparisons": len(samples) * 64,
        "score_comparisons": len(samples) * 9,
        "dot_products_checked": len(lines),
        "hidden_and_score_parity": "exact, all values",
        "prediction_parity": "exact (scores exact, argmax unchanged)",
        "historical_16_sample_experiment": {
            "samples": 16, "classes_represented": "benign only",
            "dot_products_checked": 1168,
            "note": "superseded: first 16 frozen-test samples are "
                    "all benign; kept as historical evidence only"},
        "limits": ["layer-wise arithmetic parity, not an implemented "
                   "inter-layer data path",
                   "not an autonomous full-MLP accelerator",
                   "no latency/speedup measured",
                   "developer-executed (PASS/B)"],
    }
    out = ROOT / "data" / "metrics_int8_rtl_parity.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
