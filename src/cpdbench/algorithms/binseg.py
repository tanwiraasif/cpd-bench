"""Binary segmentation change point detector.

Finds change points in the mean of a series by recursively splitting it.
For each segment, it tries every split point, measures how much the split
reduces the total squared error, and keeps the best one if the reduction
is large enough. Then it repeats on the two halves.
"""

from __future__ import annotations

import numpy as np


class BinarySegmentation:
    """Binary segmentation with a squared error cost.

    Parameters
    ----------
    penalty : float or None
        A split is accepted only if it reduces the cost by more than this value.
        If None, a BIC style penalty of 2 * log(n) * variance is used, where
        the variance is estimated from the first differences of the series.
    min_size : int
        Minimum number of points allowed in a segment.
    max_changes : int or None
        Optional limit on how many change points to return.
    """

    def __init__(self, penalty=None, min_size: int = 10, max_changes=None):
        if penalty is not None and penalty <= 0:
            raise ValueError("penalty must be positive")
        if min_size < 2:
            raise ValueError("min_size must be at least 2")
        if max_changes is not None and max_changes < 1:
            raise ValueError("max_changes must be at least 1")
        self.penalty = penalty
        self.min_size = min_size
        self.max_changes = max_changes

    @staticmethod
    def _cost(cumsum, cumsum_sq, start, end):
        """Sum of squared deviations from the mean on x[start:end]."""
        length = end - start
        total = cumsum[end] - cumsum[start]
        total_sq = cumsum_sq[end] - cumsum_sq[start]
        return total_sq - total * total / length

    def _best_split(self, cumsum, cumsum_sq, start, end):
        """Return (gain, index) for the best split of x[start:end]."""
        if end - start < 2 * self.min_size:
            return 0.0, None
        base = self._cost(cumsum, cumsum_sq, start, end)
        best_gain = 0.0
        best_idx = None
        for k in range(start + self.min_size, end - self.min_size + 1):
            split_cost = (
                self._cost(cumsum, cumsum_sq, start, k)
                + self._cost(cumsum, cumsum_sq, k, end)
            )
            gain = base - split_cost
            if gain > best_gain:
                best_gain = gain
                best_idx = k
        return best_gain, best_idx

    def detect(self, series) -> list[int]:
        """Return a sorted list of indices where change points were detected."""
        x = np.asarray(series, dtype=float)
        n = len(x)
        if n < 2 * self.min_size:
            return []

        if self.penalty is None:
            diffs = np.diff(x)
            sigma2 = np.median(np.abs(diffs - np.median(diffs))) / 0.6745
            sigma2 = (sigma2 ** 2) / 2.0
            if sigma2 <= 0:
                sigma2 = 1e-8
            penalty = 2.0 * np.log(n) * sigma2
        else:
            penalty = self.penalty

        cumsum = np.concatenate([[0.0], np.cumsum(x)])
        cumsum_sq = np.concatenate([[0.0], np.cumsum(x * x)])

        change_points: list[int] = []
        # Each candidate holds (gain, split index, segment start, segment end).
        candidates = []
        gain, idx = self._best_split(cumsum, cumsum_sq, 0, n)
        if idx is not None:
            candidates.append((gain, idx, 0, n))

        while candidates:
            candidates.sort(key=lambda c: c[0])
            gain, idx, start, end = candidates.pop()  # largest gain first
            if gain <= penalty:
                break
            change_points.append(idx)
            if self.max_changes is not None and len(change_points) >= self.max_changes:
                break
            for s, e in ((start, idx), (idx, end)):
                g, i = self._best_split(cumsum, cumsum_sq, s, e)
                if i is not None:
                    candidates.append((g, i, s, e))

        return sorted(change_points)


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    data = np.concatenate([
        rng.normal(0, 1, 200),
        rng.normal(3, 1, 200),
        rng.normal(-1, 1, 200),
    ])
    print("Detected change points:", BinarySegmentation().detect(data))
