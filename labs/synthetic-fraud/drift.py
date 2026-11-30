"""Advisory-only drift report over deterministic synthetic feature distributions."""
import json
import math

from model import FEATURES, dataset


def histogram_psi(reference_counts, current_counts):
    def frequencies(counts):
        smoothed = [value + 1e-6 for value in counts]
        total = sum(smoothed)
        return [value / total for value in smoothed]
    a, b = frequencies(reference_counts), frequencies(current_counts)
    return sum((q - p) * math.log(q / p) for p, q in zip(a, b))


class DriftWindow:
    """Fixed-size, non-overlapping windows of histograms; retains no raw rows."""
    size = 200
    bins = 10

    def __init__(self, seed):
        self.reference = [[0] * self.bins for _ in FEATURES]
        for row, _ in dataset(seed)[:self.size]:
            self._count(self.reference, row)
        self.counts = [[0] * self.bins for _ in FEATURES]
        self.pending = self.completed = 0
        self.latest = [0.0] * len(FEATURES)

    def _count(self, histogram, row):
        for i, value in enumerate(row):
            histogram[i][min(self.bins - 1, int(value * self.bins))] += 1

    def observe(self, rows):
        # Called under the serving handler's lock, only after the entire request validates.
        for row in rows:
            self._count(self.counts, row)
            self.pending += 1
            if self.pending == self.size:
                self.latest = [histogram_psi(a, b) for a, b in zip(self.reference, self.counts)]
                self.completed += 1
                self.pending = 0
                self.counts = [[0] * self.bins for _ in FEATURES]

    def metrics(self):
        return [
            '# TYPE fraud_drift_windows_total counter', f'fraud_drift_windows_total {self.completed}',
            '# TYPE fraud_drift_pending_rows gauge', f'fraud_drift_pending_rows {self.pending}',
            '# TYPE fraud_drift_window_ready gauge', f'fraud_drift_window_ready {int(self.completed > 0)}',
            '# TYPE fraud_feature_psi gauge', *[f'fraud_feature_psi{{feature="{name}"}} {value:.6f}' for name, value in zip(FEATURES, self.latest)],
        ]


def population_stability_index(reference, current, bins=10):
    if type(bins) is not int or not 2 <= bins <= 50:
        raise ValueError("invalid bin count")
    def frequencies(values):
        if len(values) < 20:
            raise ValueError("at least 20 observations required")
        counts = [1e-6] * bins
        for value in values:
            if type(value) not in (int, float) or not 0 <= value <= 1 or not math.isfinite(value):
                raise ValueError("normalized finite features required")
            counts[min(bins - 1, int(value * bins))] += 1
        total = sum(counts)
        return [count / total for count in counts]
    a, b = frequencies(reference), frequencies(current)
    return sum((q - p) * math.log(q / p) for p, q in zip(a, b))


def report(reference, current, threshold=0.25):
    if not isinstance(threshold, (float, int)) or isinstance(threshold, bool) or not 0 < threshold < 10:
        raise ValueError("invalid threshold")
    if any(not isinstance(row, (list, tuple)) or len(row) != len(FEATURES) for row in reference + current):
        raise ValueError("three features required per row")
    values = {name: population_stability_index([row[i] for row in reference], [row[i] for row in current]) for i, name in enumerate(FEATURES)}
    return {"features": {name: round(value, 6) for name, value in values.items()}, "drifted": [name for name, value in values.items() if value >= threshold], "mode": "advisory-only", "automatic_retraining": False}


def examples():
    baseline = [row for row, _ in dataset(42)[:200]]
    shifted = [[min(1, row[0] + .35), row[1], row[2]] for row in baseline]
    return baseline, shifted


if __name__ == "__main__":
    print(json.dumps(report(*examples()), indent=2))
