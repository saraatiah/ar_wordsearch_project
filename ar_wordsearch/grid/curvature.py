"""Paper bow: a smooth correction on top of the homography.

A homography is exact only for flat paper. A hand-held sheet bends, and its
letters can end up almost a full cell away from where the homography puts them.
``bend`` is a cubic polynomial over the grid that gives this offset, in cells,
for every point of the warped image. ``None`` means the paper is flat.

The bend belongs to the paper, not to the camera, so tracking can move the
homography and keep the bend.
"""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

_POWERS = [(i, j) for i in range(4) for j in range(4 - i)]
# Map nodes are this far apart; a cubic is almost linear between them.
_NODE_PX = 8


def fit_bend(cells: np.ndarray, offsets: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Least-squares bend from ``offsets`` seen at ``cells`` (x, y in cell units)."""
    bend, *_ = np.linalg.lstsq(_terms(cells, rows, cols), offsets, rcond=None)
    return bend


def bend_offsets(bend: np.ndarray, cells: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Offset in cells at each (x, y) position given in cell units."""
    return _terms(cells, rows, cols) @ bend


def bend_points(
    points: np.ndarray, bend: Optional[np.ndarray], rows: int, cols: int, cell_size: int
) -> np.ndarray:
    """Flat warped pixels -> pixels of the plain homography warp."""
    points = np.asarray(points, np.float64).reshape(-1, 2)
    if bend is None:
        return points
    return points + cell_size * bend_offsets(bend, (points + 0.5) / cell_size, rows, cols)


def unbend_points(
    points: np.ndarray, bend: Optional[np.ndarray], rows: int, cols: int, cell_size: int
) -> np.ndarray:
    """Inverse of ``bend_points``, by fixed-point iteration."""
    points = np.asarray(points, np.float64).reshape(-1, 2)
    flat = points
    if bend is not None:
        for _ in range(20):
            flat = points - (bend_points(flat, bend, rows, cols, cell_size) - flat)
    return flat


def warp_bent(
    gray: np.ndarray, h_inv: np.ndarray, bend: np.ndarray, rows: int, cols: int, cell_size: int
) -> np.ndarray:
    """Sample a flat, evenly spaced grid from an image of bent paper."""
    width, height = cols * cell_size, rows * cell_size
    # One extra node on every side, so that no pixel is extrapolated.
    xs = (np.arange(-1, width // _NODE_PX + 2) + 0.5) * _NODE_PX - 0.5
    ys = (np.arange(-1, height // _NODE_PX + 2) + 0.5) * _NODE_PX - 0.5
    nodes = np.stack(np.meshgrid(xs, ys), axis=-1).reshape(-1, 2)
    bent = bend_points(nodes, bend, rows, cols, cell_size)
    source = cv2.perspectiveTransform(bent[None], h_inv)[0]
    source = source.reshape(len(ys), len(xs), 2).astype(np.float32)
    dense = cv2.resize(source, None, fx=_NODE_PX, fy=_NODE_PX, interpolation=cv2.INTER_LINEAR)
    dense = dense[_NODE_PX:_NODE_PX + height, _NODE_PX:_NODE_PX + width]
    return cv2.remap(gray, dense, None, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT)


def _terms(cells: np.ndarray, rows: int, cols: int) -> np.ndarray:
    cells = np.asarray(cells, np.float64).reshape(-1, 2)
    x, y = cells[:, 0] * 2.0 / cols - 1.0, cells[:, 1] * 2.0 / rows - 1.0
    return np.stack([x**i * y**j for i, j in _POWERS], axis=1)
