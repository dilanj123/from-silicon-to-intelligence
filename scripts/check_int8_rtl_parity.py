"""End-to-end trained-model parity through the RTL primitive.

Software-orchestrated simulation: for each exported sample, every
hidden neuron (64, width 40) and output neuron (9, width 64) is run
as one int8_dot4 dot product in Icarus, using the actual trained
weights and activations from data/int8_model.json. Hidden values,
output scores and final predictions must match the Python integer
reference exactly. This is NOT an autonomous full-MLP hardware
accelerator (no sequencer/memory/host interface) and makes no
performance claim.

Run from repo root: python3 -m scripts.check_int8_rtl_parity
Needs iverilog/vvp on PATH or IVERILOG/VVP set.
Writes data/metrics_int8_rtl_parity.json.
"""

import json
import os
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
    result = {
        "method": "software-orchestrated RTL simulation (Icarus), "
                  "one int8_dot4 dot product per neuron",
        "model_payload_sha256": model["payload_sha256"],
        "samples": len(model["samples"]),
        "hidden_neurons_per_sample": 64,
        "output_neurons_per_sample": 9,
        "dot_products_checked": len(lines),
        "hidden_and_score_parity": "exact, all values",
        "prediction_parity": "exact (scores exact, argmax unchanged)",
        "limits": ["not an autonomous full-MLP accelerator",
                   "no latency/speedup measured",
                   "developer-executed (PASS/B)"],
    }
    out = ROOT / "data" / "metrics_int8_rtl_parity.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
