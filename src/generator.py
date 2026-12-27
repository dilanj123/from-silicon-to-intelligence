"""Make synthetic SoC telemetry traces.

The data is invented for this project. It is not from Arm, a customer,
or any real chip.
"""

import hashlib

import numpy as np


# The nine scenarios we want to tell apart.
CLASSES = [
    "benign",
    "benign_shift",
    "parser_backpressure",
    "book_hazard",
    "coherence_thrash",
    "fifo_overflow_risk",
    "timing_marginality",
    "thermal_throttle",
    "sensor_drift",
]

# The eight numbers recorded at each step of a trace.
CHANNELS = [
    "throughput",
    "latency",
    "stall_rate",
    "fifo_occ",
    "coherence_miss",
    "timing_slack",
    "temperature",
    "sensor_noise",
]

# Normal average value for each channel, in CHANNELS order.
BASE = np.array([0.80, 0.30, 0.10, 0.35, 0.08, 0.45, 0.55, 0.05])

# How each fault moves the channel averages, in CHANNELS order.
# The effects overlap on purpose, so the classes are not trivial.
EFFECT = {
    "benign":              [0, 0, 0, 0, 0, 0, 0, 0],
    "benign_shift":        [0.12, -0.05, 0.02, 0.08, 0.02, 0, 0.03, 0],
    "parser_backpressure": [-0.25, 0.30, 0.35, 0.30, 0.02, 0, 0.02, 0],
    "book_hazard":         [-0.18, 0.22, 0.28, 0.05, 0.05, -0.05, 0, 0],
    "coherence_thrash":    [-0.20, 0.28, 0.18, 0.02, 0.45, -0.03, 0.05, 0],
    "fifo_overflow_risk":  [-0.10, 0.15, 0.12, 0.55, 0, 0, 0, 0],
    "timing_marginality":  [-0.05, 0.10, 0.08, 0, 0, -0.40, 0.08, 0],
    "thermal_throttle":    [-0.30, 0.18, 0.15, 0.05, 0.02, -0.08, 0.40, 0],
    "sensor_drift":        [0.02, 0.05, 0.02, 0.03, 0.03, -0.05, 0.10, 0.45],
}


def make_one_trace(rng, class_name, steps):
    """Make one trace for one scenario."""
    # Each trace gets its own small offset, like a different run.
    scenario_offset = rng.normal(0, 0.04, len(CHANNELS))

    # Some traces show the fault more strongly than others.
    severity = rng.uniform(0.65, 1.25)

    # The fault grows over the window instead of appearing at once.
    # ramp goes from 0.5 at the first step to 1.0 at the last step.
    time = np.linspace(0, 1, steps).reshape(steps, 1)
    ramp = 0.5 + 0.5 * time

    effect = np.array(EFFECT[class_name])
    mean = BASE + scenario_offset + effect * severity * ramp

    # Noise that carries over from one step to the next, like real
    # telemetry. Each step keeps 60% of the previous noise.
    noise = rng.normal(0, 0.055, (steps, len(CHANNELS)))
    smooth_noise = np.zeros_like(noise)
    for step in range(1, steps):
        smooth_noise[step] = 0.6 * smooth_noise[step - 1] + noise[step]

    trace = mean + smooth_noise
    return np.clip(trace, -0.2, 1.6)


def generate(n_per_class=120, steps=64, seed=20261227):
    """Make traces for every class.

    Returns the traces, the class number for each trace, and a group
    number for each trace. The group numbers let the train/test split
    keep whole scenarios apart.
    """
    rng = np.random.default_rng(seed)

    traces = []
    labels = []
    groups = []
    group_id = 0

    for class_number, class_name in enumerate(CLASSES):
        for _ in range(n_per_class):
            trace = make_one_trace(rng, class_name, steps)
            traces.append(trace)
            labels.append(class_number)
            groups.append(group_id)
            group_id += 1

    return np.array(traces), np.array(labels), np.array(groups)


def data_hash(traces, labels):
    """A fingerprint of the data, so we can prove it is reproducible."""
    hasher = hashlib.sha256()
    hasher.update(np.round(traces, 6).tobytes())
    hasher.update(labels.tobytes())
    return hasher.hexdigest()


def features(traces):
    """Summarise each trace with simple window statistics.

    Only the trace values are used. The fault settings from the
    generator are never used as inputs, so nothing leaks.
    """
    mean = traces.mean(axis=1)
    std = traces.std(axis=1)
    p95 = np.percentile(traces, 95, axis=1)
    maximum = traces.max(axis=1)

    # How much each channel changed from the start to the end.
    first_steps = traces[:, :8].mean(axis=1)
    last_steps = traces[:, -8:].mean(axis=1)
    slope = last_steps - first_steps

    return np.hstack([mean, std, p95, maximum, slope])


# Names for the feature columns, in the same order features() returns.
FEATURE_NAMES = []
for stat in ("mean", "std", "p95", "max", "slope"):
    for channel in CHANNELS:
        FEATURE_NAMES.append(channel + "_" + stat)
