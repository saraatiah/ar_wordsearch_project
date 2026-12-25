"""Infer unknown grid size from projection-profile periodicity (8..16)."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

MIN_GRID = 8
MAX_GRID = 16


def estimate_count(
    profile: np.ndarray,
    lo: int = MIN_GRID,
    hi: int = MAX_GRID,
    n_lags: int = 4,
) -> Tuple[int, float, float]:
    """
    Integer N in [lo, hi] such that the profile repeats with period L / N.

    Comb test on the unbiased autocorrelation: for the right N the correlation
    is high at lags k * L/N and low at (k - 0.5) * L/N.
    Returns (N, confidence, margin_to_second_best).
    """
    length = len(profile)
    p = profile.astype(np.float64)
    p = p - p.mean()
    denom = float(np.dot(p, p))
    if length < 4 * hi or denom < 1e-9:
        return 0, 0.0, 0.0
    ac = np.correlate(p, p, mode="full")[length - 1:] / denom
    ac = ac * (length / (length - np.arange(length)))
    x = np.arange(length, dtype=np.float64)
    ks = np.arange(1, n_lags + 1)

    scores = {}
    for n in range(lo, hi + 1):
        period = length / n
        whole = np.interp(ks * period, x, ac).mean()
        half = np.interp((ks - 0.5) * period, x, ac).mean()
        scores[n] = whole - half
    order = sorted(scores, key=scores.get, reverse=True)
    best = order[0]
    margin = scores[best] - scores[order[1]]
    return best, float(scores[best]), float(margin)


def _robust_line(idx: np.ndarray, vals: np.ndarray, weights: np.ndarray) -> Tuple[float, float]:
    keep = weights > 0
    for _ in range(2):
        b, a = np.polyfit(idx[keep], vals[keep], 1, w=np.sqrt(weights[keep]))
        res = np.abs(vals - (a + b * idx))
        mad = np.median(res[keep]) + 1e-6
        keep = keep & (res < 3.0 * 1.4826 * mad + 0.5)
        if keep.sum() < max(4, len(idx) // 2):
            break
    return float(a), float(b)


def lattice_extents(
    binary: np.ndarray,
    rows: int,
    cols: int,
    cell_size: int,
) -> Optional[Tuple[float, float, float, float]]:
    """
    Letter-centroid lattice edges (xl, xr, yt, yb) in warped pixel coordinates.
    centre_i = a + b * i, so cell edges sit at a - b/2 and a + b*(n-1) + b/2.
    """
    ink = (binary > 0).astype(np.float64)
    xs = np.arange(cell_size, dtype=np.float64)
    out = []
    for axis, n in ((0, cols), (1, rows)):
        prof = ink.sum(axis=axis).reshape(n, cell_size)
        mass = prof.sum(axis=1)
        if (mass > 0).sum() < max(4, n // 2):
            return None
        cen = (prof * xs).sum(axis=1) / np.maximum(mass, 1e-9) + np.arange(n) * cell_size
        a, b = _robust_line(np.arange(n, dtype=np.float64), cen, mass)
        out.append((a - b / 2.0, a + b * (n - 1) + b / 2.0))
    (xl, xr), (yt, yb) = out
    return xl, xr, yt, yb


def trim_spread(trims: Tuple[int, int, int, int]) -> int:
    return int(max(trims) - min(trims))
