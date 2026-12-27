"""Two ways to classify a trace: hand-written rules, and a small
softmax classifier trained with plain numpy.
"""

import numpy as np

from .generator import CHANNELS, CLASSES


def channel_index(name):
    """Position of a channel in a trace, for example fifo_occ -> 3."""
    return CHANNELS.index(name)


def rule_for_one_trace(averages):
    """Pick a class using simple thresholds on the channel averages.

    The order matters: the most distinctive faults are checked first.
    """
    if averages[channel_index("sensor_noise")] > 0.28:
        return "sensor_drift"
    if averages[channel_index("fifo_occ")] > 0.72:
        return "fifo_overflow_risk"
    if averages[channel_index("coherence_miss")] > 0.32:
        return "coherence_thrash"
    if averages[channel_index("timing_slack")] < 0.18:
        return "timing_marginality"
    if averages[channel_index("temperature")] > 0.82:
        return "thermal_throttle"

    stalling = averages[channel_index("stall_rate")] > 0.34
    fifo_busy = averages[channel_index("fifo_occ")] > 0.50
    if stalling and fifo_busy:
        return "parser_backpressure"
    if averages[channel_index("stall_rate")] > 0.28:
        return "book_hazard"
    if averages[channel_index("throughput")] > 0.88:
        return "benign_shift"
    return "benign"


def rule_baseline(traces):
    """Run the threshold rules on every trace."""
    averages = traces.mean(axis=1)

    predictions = []
    for row in averages:
        class_name = rule_for_one_trace(row)
        predictions.append(CLASSES.index(class_name))

    return np.array(predictions)


class Softmax:
    """A simple classifier: one weight per feature per class.

    Training is plain gradient descent, written out step by step.
    """

    def fit(self, feature_rows, labels, epochs=600, learning_rate=0.5,
            weight_decay=0.001, seed=0):
        # Scale each feature using the training rows only.
        # Using test rows here would leak information about the test set.
        self.feature_mean = feature_rows.mean(axis=0)
        self.feature_std = feature_rows.std(axis=0) + 1e-9
        scaled = (feature_rows - self.feature_mean) / self.feature_std

        n_rows = scaled.shape[0]
        n_features = scaled.shape[1]
        n_classes = int(labels.max()) + 1

        # Start with small random weights and zero biases.
        rng = np.random.default_rng(seed)
        weights = rng.normal(0, 0.01, (n_features, n_classes))
        biases = np.zeros(n_classes)

        # One-hot targets: a row of zeros with a 1 at the true class.
        targets = np.eye(n_classes)[labels]

        for _ in range(epochs):
            # Score every class, then turn scores into probabilities.
            scores = scaled @ weights + biases
            scores = scores - scores.max(axis=1, keepdims=True)
            probabilities = np.exp(scores)
            probabilities = probabilities / probabilities.sum(axis=1, keepdims=True)

            # Gradient of the cross-entropy loss.
            gradient = (probabilities - targets) / n_rows

            # One gradient descent step. Weight decay keeps weights small.
            step = scaled.T @ gradient + weight_decay * weights
            weights = weights - learning_rate * step
            biases = biases - learning_rate * gradient.sum(axis=0)

        self.weights = weights
        self.biases = biases
        return self

    def predict_proba(self, feature_rows):
        """Return a probability for every class, for each row."""
        scaled = (feature_rows - self.feature_mean) / self.feature_std
        scores = scaled @ self.weights + self.biases
        scores = scores - scores.max(axis=1, keepdims=True)
        probabilities = np.exp(scores)
        return probabilities / probabilities.sum(axis=1, keepdims=True)

    def predict(self, feature_rows):
        """Return the most likely class number for each row."""
        return self.predict_proba(feature_rows).argmax(axis=1)


def group_split(labels, groups, test_fraction=0.25, seed=7):
    """Split into train and test, keeping groups apart.

    Every class gets the same fraction in the test set, and no group
    appears on both sides.
    """
    rng = np.random.default_rng(seed)

    test_rows = []
    for class_number in np.unique(labels):
        rows = np.where(labels == class_number)[0]
        rng.shuffle(rows)
        n_test = int(len(rows) * test_fraction)
        test_rows.extend(rows[:n_test])

    test_rows = sorted(test_rows)
    test_set = set(test_rows)

    train_rows = []
    for row in range(len(labels)):
        if row not in test_set:
            train_rows.append(row)

    # Safety check: the split must not share a group.
    train_groups = set(groups[train_rows].tolist())
    test_groups = set(groups[test_rows].tolist())
    assert not (train_groups & test_groups), "group leakage"

    return np.array(train_rows), np.array(test_rows)


def class_scores(labels, predictions, class_number):
    """Precision, recall and F1 for one class."""
    predicted = predictions == class_number
    actual = labels == class_number
    true_positive = int((actual & predicted).sum())
    false_positive = int((~actual & predicted).sum())
    false_negative = int((actual & ~predicted).sum())

    if true_positive + false_positive > 0:
        precision = true_positive / (true_positive + false_positive)
    else:
        precision = 0.0

    if true_positive + false_negative > 0:
        recall = true_positive / (true_positive + false_negative)
    else:
        recall = 0.0

    if precision + recall > 0:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = 0.0

    return precision, recall, f1


def accuracy_interval(labels, predictions):
    """95% confidence interval for accuracy, by bootstrap resampling."""
    rng = np.random.default_rng(0)
    correct = (labels == predictions).astype(float)

    resampled_accuracies = []
    for _ in range(1000):
        sample = rng.integers(0, len(labels), len(labels))
        resampled_accuracies.append(correct[sample].mean())

    low, high = np.percentile(resampled_accuracies, [2.5, 97.5])
    return [round(float(low), 4), round(float(high), 4)]


def metrics(labels, predictions):
    """Accuracy, macro F1, per-class scores and a confusion matrix."""
    accuracy = float((labels == predictions).mean())

    per_class = {}
    f1_scores = []
    for class_number, class_name in enumerate(CLASSES):
        precision, recall, f1 = class_scores(labels, predictions, class_number)
        f1_scores.append(f1)
        per_class[class_name] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": int((labels == class_number).sum()),
        }

    # Confusion matrix: row = true class, column = predicted class.
    confusion = []
    for true_class in range(len(CLASSES)):
        row = []
        for predicted_class in range(len(CLASSES)):
            match = (labels == true_class) & (predictions == predicted_class)
            count = int(match.sum())
            row.append(count)
        confusion.append(row)

    return {
        "accuracy": round(accuracy, 4),
        "accuracy_ci95": accuracy_interval(labels, predictions),
        "macro_f1": round(float(np.mean(f1_scores)), 4),
        "per_class": per_class,
        "confusion": confusion,
    }


def benign_shift_false_fault_rate(labels, predictions):
    """How often a benign workload shift is reported as a fault.

    This is the negative control: a harmless change in workload
    should not be called a fault.
    """
    benign_shift = CLASSES.index("benign_shift")
    fault_classes = set(range(2, len(CLASSES)))

    false_faults = 0
    total = 0
    for true_label, predicted_label in zip(labels, predictions):
        if true_label == benign_shift:
            total += 1
            if predicted_label in fault_classes:
                false_faults += 1

    if total == 0:
        return 0.0
    return round(false_faults / total, 4)
