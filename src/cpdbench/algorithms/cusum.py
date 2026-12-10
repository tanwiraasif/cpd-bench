#CUSUM CHANGE POINT DETECTOR
"""CUSUM change point detector.

A two-sided cumulative sum detector for shifts in the mean of a series.
It standardises the data using a baseline period, then tracks cumulative
deviations upward and downward. When either sum crosses a threshold,
a change point is flagged and the sums are reset.
"""

from __future__ import annotations

import numpy as np


class CUSUM:
    """Two-sided CUSUM change point detector.

    Parameters
    ----------
    threshold : float
        Decision threshold h. Higher means fewer false alarms but slower detection.
    drift : float
        Allowance k, the smallest shift (in standard deviations) worth detecting.
    baseline : int
        Number of initial points used to estimate the mean and standard deviation.
    """

        def __init__(self, threshold: float = 10.0, drift: float = 0.5, baseline: int = 50):
            if threshold <= 0:
            raise ValueError("threshold must be positive")
        if drift < 0:
            raise ValueError("drift must be non-negative")
        if baseline < 2:
            raise ValueError("baseline must be at least 2")
        self.threshold = threshold
        self.drift = drift
        self.baseline = baseline

    def detect(self, series) -> list[int]:
        """Return a list of indices where change points were detected."""
        x = np.asarray(series, dtype=float)
        n = len(x)
        if n <= self.baseline:
            return []

        change_points: list[int] = []
        start = 0  # start of the current segment

        while start + self.baseline < n:
            ref = x[start : start + self.baseline]
            mu = ref.mean()
            sigma = ref.std(ddof=1)
            if sigma == 0:
                sigma = 1e-8

            s_pos = 0.0
            s_neg = 0.0
            found = None

            for i in range(start + self.baseline, n):
                z = (x[i] - mu) / sigma
                s_pos = max(0.0, s_pos + z - self.drift)
                s_neg = max(0.0, s_neg - z - self.drift)
                if s_pos > self.threshold or s_neg > self.threshold:
                    found = i
                    break

            if found is None:
                break
            change_points.append(found)
            start = found  # restart with a new baseline after the change

        return change_points


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    data = np.concatenate([
        rng.normal(0, 1, 200),
        rng.normal(3, 1, 200),
        rng.normal(-1, 1, 200),
    ])
        detector = CUSUM(threshold=10.0, drift=0.5, baseline=50)
    print("Detected change points:", detector.detect(data))
