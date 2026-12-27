"""Synthetic SoC/FPGA telemetry generator. No Arm/customer data."""
import hashlib, json
import numpy as np

CLASSES = ["benign","benign_shift","parser_backpressure","book_hazard",
 "coherence_thrash","fifo_overflow_risk","timing_marginality",
 "thermal_throttle","sensor_drift"]
CHANNELS = ["throughput","latency","stall_rate","fifo_occ",
 "coherence_miss","timing_slack","temperature","sensor_noise"]
# baseline means per channel
BASE = np.array([0.80,0.30,0.10,0.35,0.08,0.45,0.55,0.05])
# fault effect on means (deliberately overlapping)
EFFECT = {
 "benign":            [0,0,0,0,0,0,0,0],
 "benign_shift":      [0.12,-0.05,0.02,0.08,0.02,0,0.03,0],
 "parser_backpressure":[-0.25,0.30,0.35,0.30,0.02,0,0.02,0],
 "book_hazard":       [-0.18,0.22,0.28,0.05,0.05,-0.05,0,0],
 "coherence_thrash":  [-0.20,0.28,0.18,0.02,0.45,-0.03,0.05,0],
 "fifo_overflow_risk":[-0.10,0.15,0.12,0.55,0,0,0,0],
 "timing_marginality":[-0.05,0.10,0.08,0,0,-0.40,0.08,0],
 "thermal_throttle":  [-0.30,0.18,0.15,0.05,0.02,-0.08,0.40,0],
 "sensor_drift":      [0.02,0.05,0.02,0.03,0.03,-0.05,0.10,0.45],
}

def generate(n_per_class=120, steps=64, seed=20261227):
    rng = np.random.default_rng(seed)
    X, y, groups = [], [], []
    gid = 0
    for ci, cls in enumerate(CLASSES):
        for i in range(n_per_class):
            # scenario-level variation (group): shared offset, split by group
            scenario_offset = rng.normal(0, 0.04, len(CHANNELS))
            severity = rng.uniform(0.65, 1.25)
            t = np.linspace(0, 1, steps)[:, None]
            ramp = 0.5 + 0.5 * t  # fault develops over window
            mean = BASE + scenario_offset + np.array(EFFECT[cls]) * severity * ramp
            noise = rng.normal(0, 0.055, (steps, len(CHANNELS)))
            # autocorrelated noise component
            ar = np.zeros_like(noise)
            for s in range(1, steps):
                ar[s] = 0.6 * ar[s-1] + noise[s]
            trace = np.clip(mean + ar, -0.2, 1.6)
            X.append(trace); y.append(ci); groups.append(gid); gid += 1
    return np.array(X), np.array(y), np.array(groups)

def data_hash(X, y):
    h = hashlib.sha256()
    h.update(np.round(X, 6).tobytes()); h.update(y.tobytes())
    return h.hexdigest()

def features(X):
    """Window aggregates only; no label/injection parameters (leakage-safe)."""
    feats = [X.mean(1), X.std(1), np.percentile(X, 95, axis=1), X.max(1),
             X[:, -8:].mean(1) - X[:, :8].mean(1)]
    return np.hstack(feats)

FEATURE_NAMES = [f"{c}_{s}" for s in ("mean","std","p95","max","slope") for c in CHANNELS]
