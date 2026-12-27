import json
import numpy as np
from .generator import generate, features, data_hash, CLASSES
from .models import rule_baseline, Softmax, group_split, metrics

def run():
    X, y, groups = generate()
    F = features(X)
    train, test = group_split(y, groups)
    rule = metrics(y[test], rule_baseline(X[test]))
    clf = Softmax().fit(F[train], y[train])
    pred = clf.predict(F[test])
    model = metrics(y[test], pred)
    # negative control: benign_shift flagged as a fault class
    bs = CLASSES.index("benign_shift")
    mask = y[test] == bs
    fault_classes = set(range(2, len(CLASSES)))
    false_fault = float(np.mean([p in fault_classes for p in pred[mask]])) if mask.any() else 0.0
    result = {"seed": 20261227, "n": int(len(y)), "train": int(len(train)), "test": int(len(test)),
              "classes": CLASSES, "data_sha256": data_hash(X, y),
              "chance_accuracy": round(1/len(CLASSES),4),
              "rule_baseline": rule, "softmax_classifier": model,
              "benign_shift_false_fault_rate": round(false_fault,4),
              "leakage_controls": ["group-disjoint split","scaler fit on train only",
                                   "features are window aggregates, no injection parameters"]}
    return result

if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
