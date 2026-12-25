"""Rows and columns recovered from the letters themselves.

The frame can be bent, touched by a finger, or merged with its surroundings.
The letters inside it stay separate and evenly spaced, so the grid is grown
from one letter to its neighbours. The expected step is updated on the way,
which lets the lattice follow perspective and bent paper.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from ar_wordsearch.grid.equal_spacing import MAX_GRID, MIN_GRID
from ar_wordsearch.grid.frame import odd_kernel, order_corners

_MIN_LETTER_PX = 6
# How far a letter may be from its predicted place, in steps.
_STEP_TOLERANCE = 0.33
# An outer row or column belongs to the grid when this much of it is present.
_MIN_LINE_FILL = 0.6
_MIN_FILL = 0.85
_MAX_SEEDS = 48


@dataclass
class Lattice:
    rows: int
    cols: int
    corners: np.ndarray  # best flat fit, in image pixels, ordered like T2
    cells: np.ndarray  # (n, 2) column and row of each letter
    points: np.ndarray  # (n, 2) letter centres in image pixels


def find_letters(gray: np.ndarray, region: Optional[np.ndarray] = None) -> np.ndarray:
    """(n, 3) array: centre x, centre y, and size of letter-like ink blobs.

    ``region`` limits the search to the bounding box of a polygon.
    """
    block = odd_kernel(min(gray.shape) // 16, 15)
    max_size = min(gray.shape) / 8
    x0 = y0 = 0
    if region is not None:
        high = np.array(gray.shape[::-1])
        x0, y0 = np.clip(np.floor(region.min(axis=0)), 0, high).astype(int)
        x1, y1 = np.clip(np.ceil(region.max(axis=0)), 0, high).astype(int)
        gray = gray[y0:y1, x0:x1]
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    ink = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV,
        block, 15,
    )
    _, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    x, y, w, h, area = stats[1:].T.astype(np.float64)
    size = np.maximum(w, h)
    keep = (size >= _MIN_LETTER_PX) & (size <= max_size) & (area >= 0.12 * size**2)
    return np.stack([x0 + x + (w - 1) / 2, y0 + y + (h - 1) / 2, size], axis=1)[keep]


def find_lattice(letters: np.ndarray, square: bool = True) -> Optional[Lattice]:
    """The largest complete grid of letters, or None."""
    if len(letters) < MIN_GRID * MIN_GRID * _MIN_FILL:
        return None
    middle = np.median(letters[:, :2], axis=0)
    by_distance = np.argsort(np.linalg.norm(letters[:, :2] - middle, axis=1))
    seen = set()
    for seed in by_distance[: _MAX_SEEDS]:
        if int(seed) in seen:
            continue
        steps = _first_steps(letters, int(seed))
        if steps is None:
            continue
        grown = _grow(letters, int(seed), *steps)
        seen.update(grown.values())
        lattice = _crop(letters, grown, square)
        if lattice is not None:
            return lattice
    return None


def _first_steps(letters: np.ndarray, seed: int):
    """Steps to the next column and row around ``seed``."""
    delta = letters[:, :2] - letters[seed, :2]
    dist = np.linalg.norm(delta, axis=1)
    order = np.argsort(dist)[1:9]
    for i in order:
        a, da = delta[i], dist[i]
        if da < 0.8 * letters[seed, 2]:
            continue
        for j in order:
            b, db = delta[j], dist[j]
            cross = a[0] * b[1] - a[1] * b[0]
            # Right-handed, far from parallel, and of similar length.
            if cross > 0.7 * da * db and 0.6 < db / da < 1.7:
                return a, b
    return None


def _grow(letters: np.ndarray, seed: int, a: np.ndarray, b: np.ndarray) -> dict:
    """Best-first growth. Returns {(column, row): letter index}."""
    points, sizes = letters[:, :2], letters[:, 2]
    placed, used = {}, set()
    heap = [(0.0, 0, seed, (0, 0), a, b)]
    count = 1
    while heap:
        _, _, i, cell, a, b = heapq.heappop(heap)
        if cell in placed or i in used:
            continue
        placed[cell] = i
        used.add(i)
        for dc, dr in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nxt = (cell[0] + dc, cell[1] + dr)
            if nxt in placed:
                continue
            step = dc * a + dr * b
            length = np.hypot(*step)
            miss = np.hypot(*(points - points[i] - step).T)
            j = int(miss.argmin())
            if miss[j] > _STEP_TOLERANCE * length or j in used:
                continue
            if not 0.5 < sizes[j] / sizes[i] < 2.0:
                continue
            seen = (points[j] - points[i]) * (dc + dr)
            na = 0.5 * (a + seen) if dc else a
            nb = 0.5 * (b + seen) if dr else b
            heapq.heappush(heap, (miss[j] / length, count, j, nxt, na, nb))
            count += 1
    return placed


def _crop(letters: np.ndarray, grown: dict, square: bool) -> Optional[Lattice]:
    """Drop stray outer lines, check the size, and fit the flat pose."""
    if len(grown) < MIN_GRID * MIN_GRID * _MIN_FILL:
        return None
    cells = np.array(list(grown), int)
    index = np.array(list(grown.values()), int)
    cells -= cells.min(axis=0)
    filled = np.zeros(cells.max(axis=0)[::-1] + 1, bool)
    filled[cells[:, 1], cells[:, 0]] = True

    top, bottom, left, right = 0, filled.shape[0], 0, filled.shape[1]
    while bottom - top >= MIN_GRID and right - left >= MIN_GRID:
        part = filled[top:bottom, left:right]
        fill = [part[0].mean(), part[-1].mean(), part[:, 0].mean(), part[:, -1].mean()]
        worst = int(np.argmin(fill))
        if fill[worst] >= _MIN_LINE_FILL:
            break
        top, bottom = top + (worst == 0), bottom - (worst == 1)
        left, right = left + (worst == 2), right - (worst == 3)
    rows, cols = bottom - top, right - left
    if not (MIN_GRID <= rows <= MAX_GRID and MIN_GRID <= cols <= MAX_GRID):
        return None
    if square and rows != cols:
        return None
    if filled[top:bottom, left:right].mean() < _MIN_FILL:
        return None

    cells -= (left, top)
    inside = (cells >= 0).all(axis=1) & (cells < (cols, rows)).all(axis=1)
    cells, points = cells[inside], letters[index[inside], :2]
    pose, _ = cv2.findHomography(cells + 0.5, points, 0)
    if pose is None:
        return None
    rect = np.float64([[[0, 0], [cols, 0], [cols, rows], [0, rows]]])
    corners = cv2.perspectiveTransform(rect, pose)[0].astype(np.float32)

    # Start from the same corner as the frame detector does.
    ordered = order_corners(corners)
    turns = int(np.linalg.norm(corners - ordered[0], axis=1).argmin())
    for _ in range(turns):
        cells = np.stack([cells[:, 1], cols - 1 - cells[:, 0]], axis=1)
        rows, cols = cols, rows
    return Lattice(rows, cols, np.roll(corners, -turns, axis=0), cells, points)
