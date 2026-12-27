"""Grouped synthetic dataset (corrective increment).

Each run shares an offset and produces several traces, so a group
split is meaningful: related traces stay on one side. Workload
profiles shift the base operating point; holding one workload out
tests unseen-workload generalisation. Still synthetic: classes are
defined by the generator, so accuracy proves pipeline, not hardware.
"""
import hashlib
import numpy as np
from .generator import BASE, CLASSES, EFFECT, CHANNELS

WORKLOAD_SHIFTS = [
    np.zeros(len(CHANNELS)),
    np.array([0.06,-0.03,0.02,0.04,0.01,0.0,0.02,0.0]),
    np.array([-0.05,0.04,0.03,0.06,0.02,-0.02,0.05,0.01]),
]

def _trace(rng, class_name, steps, run_offset, workload):
    severity = rng.uniform(0.65, 1.25)
    time = np.linspace(0, 1, steps).reshape(steps, 1)
    ramp = 0.5 + 0.5 * time
    mean = BASE + WORKLOAD_SHIFTS[workload] + run_offset + np.array(EFFECT[class_name]) * severity * ramp
    noise = rng.normal(0, 0.055, (steps, len(CHANNELS)))
    smooth = np.zeros_like(noise)
    for step in range(1, steps):
        smooth[step] = 0.6 * smooth[step-1] + noise[step]
    return np.clip(mean + smooth, -0.2, 1.6)

def generate_grouped(runs_per_class_workload=10, traces_per_run=4, steps=64, seed=20261228):
    rng = np.random.default_rng(seed)
    traces, labels, run_groups, workloads = [], [], [], []
    run_id = 0
    for class_number, class_name in enumerate(CLASSES):
        for workload in range(len(WORKLOAD_SHIFTS)):
            for _ in range(runs_per_class_workload):
                run_offset = rng.normal(0, 0.04, len(CHANNELS))
                for _ in range(traces_per_run):
                    traces.append(_trace(rng, class_name, steps, run_offset, workload))
                    labels.append(class_number); run_groups.append(run_id); workloads.append(workload)
                run_id += 1
    return np.array(traces), np.array(labels), np.array(run_groups), np.array(workloads)

def generate_unknown(n=90, steps=64, seed=99):
    """Combined faults never seen in training, for abstention checks."""
    rng = np.random.default_rng(seed); traces=[]
    combos=[("parser_backpressure","thermal_throttle"),("coherence_thrash","sensor_drift"),("fifo_overflow_risk","timing_marginality")]
    for i in range(n):
        a,b=combos[i%len(combos)]; offset=rng.normal(0,0.04,len(CHANNELS))
        # average of two fault traces = combined effect, labelled unknown (-1)
        traces.append((_trace(rng,a,steps,offset,i%3)+_trace(rng,b,steps,offset,i%3))/2)
    return np.array(traces), np.full(n,-1)

def split_by_run(labels, run_groups, seed=7):
    """Train/val/test by whole runs, stratified per class. 60/20/20 of runs."""
    rng=np.random.default_rng(seed); parts=[[],[],[]]
    for class_number in np.unique(labels):
        runs=np.unique(run_groups[labels==class_number]); rng.shuffle(runs)
        n=len(runs); cuts=[runs[:int(n*.6)],runs[int(n*.6):int(n*.8)],runs[int(n*.8):]]
        for part,cut in zip(parts,cuts):
            part.extend(np.where(np.isin(run_groups,cut))[0].tolist())
    result=tuple(np.array(sorted(p)) for p in parts)
    check_disjoint(run_groups,result); return result

def check_disjoint(groups, parts):
    seen=set()
    for part in parts:
        current=set(groups[part].tolist())
        if seen & current: raise ValueError("group leakage across split")
        seen |= current
    return True

def frozen_hash(traces, labels):
    h=hashlib.sha256(); h.update(np.round(traces,6).tobytes()); h.update(labels.tobytes()); return h.hexdigest()
