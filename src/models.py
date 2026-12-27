"""Rule baseline + leakage-safe softmax classifier (numpy only)."""
import numpy as np
from .generator import CLASSES, CHANNELS

def rule_baseline(X):
    """Threshold rules on channel means. X: raw traces (n,steps,channels)."""
    m = X.mean(1); idx = {c: i for i, c in enumerate(CHANNELS)}
    pred = []
    for r in m:
        if r[idx["sensor_noise"]] > 0.28: p = "sensor_drift"
        elif r[idx["fifo_occ"]] > 0.72: p = "fifo_overflow_risk"
        elif r[idx["coherence_miss"]] > 0.32: p = "coherence_thrash"
        elif r[idx["timing_slack"]] < 0.18: p = "timing_marginality"
        elif r[idx["temperature"]] > 0.82: p = "thermal_throttle"
        elif r[idx["stall_rate"]] > 0.34 and r[idx["fifo_occ"]] > 0.50: p = "parser_backpressure"
        elif r[idx["stall_rate"]] > 0.28: p = "book_hazard"
        elif r[idx["throughput"]] > 0.88: p = "benign_shift"
        else: p = "benign"
        pred.append(CLASSES.index(p))
    return np.array(pred)

class Softmax:
    def fit(self, F, y, epochs=600, lr=0.5, l2=1e-3, seed=0):
        # scaler fit on TRAIN only (leakage control)
        self.mu, self.sd = F.mean(0), F.std(0) + 1e-9
        Z = (F - self.mu) / self.sd
        n, d = Z.shape; k = int(y.max()) + 1
        rng = np.random.default_rng(seed)
        W = rng.normal(0, 0.01, (d, k)); b = np.zeros(k)
        Y = np.eye(k)[y]
        for _ in range(epochs):
            logits = Z @ W + b; logits -= logits.max(1, keepdims=True)
            P = np.exp(logits); P /= P.sum(1, keepdims=True)
            G = (P - Y) / n
            W -= lr * (Z.T @ G + l2 * W); b -= lr * G.sum(0)
        self.W, self.b = W, b
        return self
    def predict(self, F):
        Z = (F - self.mu) / self.sd
        return (Z @ self.W + self.b).argmax(1)

def group_split(y, groups, test_frac=0.25, seed=7):
    """Stratified by class, disjoint groups (each trace is its own scenario)."""
    rng = np.random.default_rng(seed); test = []
    for c in np.unique(y):
        idx = np.where(y == c)[0]; rng.shuffle(idx)
        test.extend(idx[:int(len(idx) * test_frac)])
    test = np.array(sorted(test))
    train = np.array([i for i in range(len(y)) if i not in set(test.tolist())])
    assert not (set(groups[train]) & set(groups[test])), "group leakage"
    return train, test

def metrics(y, p, k=len(CLASSES)):
    acc = float((y == p).mean())
    f1s, per = [], {}
    for c in range(k):
        tp = int(((y == c) & (p == c)).sum()); fp = int(((y != c) & (p == c)).sum())
        fn = int(((y == c) & (p != c)).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        f1s.append(f1); per[CLASSES[c]] = {"precision": round(prec,4), "recall": round(rec,4), "f1": round(f1,4), "support": int((y==c).sum())}
    # bootstrap CI for accuracy, deterministic
    rng = np.random.default_rng(0); correct = (y == p).astype(float)
    boots = [correct[rng.integers(0, len(y), len(y))].mean() for _ in range(1000)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    cm = [[int(((y == a) & (p == b)).sum()) for b in range(k)] for a in range(k)]
    return {"accuracy": round(acc,4), "accuracy_ci95": [round(float(lo),4), round(float(hi),4)],
            "macro_f1": round(float(np.mean(f1s)),4), "per_class": per, "confusion": cm}
