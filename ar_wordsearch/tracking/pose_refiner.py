"""Task 7.3: check and refine a tracked pose against the paper's appearance.

Point-based validation only knows whether the correspondences agree with each
other. Two errors are invisible to it:

* A letter grid is periodic, so after a fast move optical flow can lock onto
  the neighbouring letters. All points then agree on a pose that is wrong by a
  whole cell. ``matching_cell_fraction`` compares the letters themselves.
* Chaining frame-to-frame motion accumulates error. ``refine_pose`` measures
  what is left against one fixed reference, so the error cannot build up.

Both work on ``GridResult.warped``, where every accepted pose shows the same
upright, equally sized cells.
"""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from ar_wordsearch.grid.detection import GridResult
from ar_wordsearch.grid.perspective import destination_rect
from ar_wordsearch.tracking.motion_estimator import rebuild_grid_from_corners
from ar_wordsearch.tracking.optical_flow import OpticalFlow

# Measured on 8x8..16x16 scenes with cells of 19-38 px: at 0.8 a correct pose
# matches at least 75% of the cells under blur and noise, and a pose that is one
# cell off matches at most 54%. 60% leaves room for a hand over 25% of the grid.
_CELL_NCC = 0.8
MIN_MATCHING_CELLS = 0.60
# Cells are compared at this size: enough to tell letters apart, and fast.
_COMPARE_CELL_PX = 16
_MIN_REFINE_INLIERS = 16
_REFINE_RANSAC_PX = 1.5
# A correction is a small residual. Anything larger is a mismatch, not drift.
_MAX_CORRECTION_CELLS = 0.25


def matching_cell_fraction(before: GridResult, after: GridResult) -> float:
    """Fraction of cells whose content is the same in both warped grids."""
    if before.warped.shape != after.warped.shape:
        return 0.0
    a, b = (cell_patches(g.warped, g.rows, g.cols) for g in (before, after))
    norm = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    ncc = (a * b).sum(axis=1) / np.maximum(norm, 1e-6)
    return float((ncc >= _CELL_NCC).mean())


def refine_pose(
    reference: np.ndarray, grid: GridResult, gray: np.ndarray, flow: OpticalFlow
) -> GridResult:
    """Correct ``grid`` so its warp lines up with the ``reference`` warp.

    Returns ``grid`` unchanged when the correction cannot be trusted.
    """
    cs = grid.cell_size
    xs, ys = np.meshgrid(np.arange(grid.cols), np.arange(grid.rows))
    centers = (np.stack([xs, ys], axis=-1).reshape(-1, 2) + 0.5) * cs - 0.5
    tracked = flow.track(reference, grid.warped, centers.astype(np.float32))
    if len(tracked.curr) < _MIN_REFINE_INLIERS:
        return grid
    residual, mask = cv2.findHomography(
        tracked.prev, tracked.curr, cv2.RANSAC, _REFINE_RANSAC_PX
    )
    if residual is None or int(mask.sum()) < _MIN_REFINE_INLIERS:
        return grid

    rect = destination_rect(grid.cols * cs, grid.rows * cs)
    moved = _map(rect, residual)
    shift = np.linalg.norm(moved - rect, axis=1).max()
    if not shift <= _MAX_CORRECTION_CELLS * cs:
        return grid
    in_image = grid.H_inv @ residual @ grid.H
    refined: Optional[GridResult] = rebuild_grid_from_corners(
        gray, _map(moved, grid.H_inv), grid, _map(grid.outer_corners, in_image)
    )
    return grid if refined is None else refined


def cell_patches(warped: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """One zero-mean row of pixels per cell of a warped grid."""
    cs = _COMPARE_CELL_PX
    small = cv2.resize(warped, (cols * cs, rows * cs), interpolation=cv2.INTER_AREA)
    cells = small.astype(np.float32).reshape(rows, cs, cols, cs).swapaxes(1, 2)
    cells = cells.reshape(rows * cols, cs * cs)
    return cells - cells.mean(axis=1, keepdims=True)


def _map(points: np.ndarray, h: np.ndarray) -> np.ndarray:
    points = np.asarray(points, np.float32).reshape(1, -1, 2)
    return cv2.perspectiveTransform(points, h)[0]
