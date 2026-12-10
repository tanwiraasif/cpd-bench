import sys
from pathlib import Path

import numpy as np

# Make the src folder importable when running tests from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cpdbench.algorithms.cusum import CUSUM  # noqa: E402


def make_series(seed: int = 0):
    rng = np.random.default_rng(seed)
    return np.concatenate([
        rng.normal(0, 1, 200),
        rng.normal(3, 1, 200),
    ])


def test_detects_mean_shift():
    data = make_series()
    cps = CUSUM(threshold=10.0, drift=0.5, baseline=50).detect(data)
    assert len(cps) >= 1
    # The first detection should land close to the true change at index 200.
    assert 195 <= cps[0] <= 230


def test_no_change_gives_few_alarms():
    rng = np.random.default_rng(1)
    data = rng.normal(0, 1, 400)
    cps = CUSUM(threshold=10.0, drift=0.5, baseline=50).detect(data)
    assert len(cps) <= 1


def test_short_series_returns_empty():
    assert CUSUM(baseline=30).detect([1.0, 2.0, 3.0]) == []


def test_invalid_parameters_raise():
    import pytest

    with pytest.raises(ValueError):
        CUSUM(threshold=-1)
    with pytest.raises(ValueError):
        CUSUM(baseline=1)
