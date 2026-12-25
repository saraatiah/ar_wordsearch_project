"""Projection-profile row/column counting."""

from __future__ import annotations

import numpy as np

from ar_wordsearch.grid.equal_spacing import estimate_count


def _periodic(n: int, period: int = 40) -> np.ndarray:
    length = n * period
    x = np.arange(length)
    return 0.2 + 0.6 * (np.cos(2 * np.pi * x / period) > 0.2).astype(np.float64)


def test_estimate_count_finds_period():
    for n in (8, 10, 12, 16):
        count, score, margin = estimate_count(_periodic(n), lo=8, hi=16)
        assert count == n
        assert score > 0
        assert margin >= 0
