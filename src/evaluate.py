"""Run the whole Phase 1 experiment and print the metrics as JSON."""

import json

from .generator import CLASSES, data_hash, features, generate
from .models import (Softmax, benign_shift_false_fault_rate,
                     group_split, metrics, rule_baseline)


def run():
    # 1. Make the synthetic data and summarise each trace.
    traces, labels, groups = generate()
    feature_rows = features(traces)

    # 2. Split into train and test, keeping groups apart.
    train_rows, test_rows = group_split(labels, groups)

    # 3. Score the hand-written rules on the test traces.
    rule_predictions = rule_baseline(traces[test_rows])
    rule_scores = metrics(labels[test_rows], rule_predictions)

    # 4. Train the classifier on the train rows, score it on test rows.
    classifier = Softmax().fit(feature_rows[train_rows], labels[train_rows])
    predictions = classifier.predict(feature_rows[test_rows])
    model_scores = metrics(labels[test_rows], predictions)

    # 5. Negative control: a benign workload shift should not be
    #    reported as a fault.
    false_fault_rate = benign_shift_false_fault_rate(
        labels[test_rows], predictions)

    result = {
        "seed": 20261227,
        "n": int(len(labels)),
        "train": int(len(train_rows)),
        "test": int(len(test_rows)),
        "classes": CLASSES,
        "data_sha256": data_hash(traces, labels),
        "chance_accuracy": round(1 / len(CLASSES), 4),
        "rule_baseline": rule_scores,
        "softmax_classifier": model_scores,
        "benign_shift_false_fault_rate": false_fault_rate,
        "leakage_controls": [
            "group-disjoint split",
            "scaler fit on train only",
            "features are window aggregates, no injection parameters",
        ],
    }
    return result


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
