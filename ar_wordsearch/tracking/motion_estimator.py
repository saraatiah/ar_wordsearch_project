"""Task 3: RANSAC homography motion estimation and grid geometry update.

Also provides the Task 0 helpers ``align_corners`` and
``rebuild_grid_from_corners``.

Coordinate convention
---------------------
``H_delta`` maps previous-frame **image** coordinates to current-frame
**image** coordinates (full-resolution ``gray_enhanced`` space: x right,
y down, origin top-left). It is estimated by
``cv2.findHomography(prev, curr, RANSAC)``, so

    curr ≈ perspectiveTransform(prev, H_delta)

``GridResult.H`` remains image → warp and ``H_inv`` warp → image, matching T2.
Tracked corners keep their established identity (TL, TR, BR, BL); they are
never reordered with ``order_corners``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Optional

import cv2
import numpy as np

from ar_wordsearch.grid.curvature import warp_bent
from ar_wordsearch.grid.detection import GridResult, cell_centers
from ar_wordsearch.grid.perspective import invert_homography, warp_quad
from ar_wordsearch.tracking.models import MotionResult, TrackedPoints


def _as_corners(points, name: str) -> np.ndarray:
    try:
        arr = np.asarray(points, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a numeric array of shape (4, 2)") from exc
    if arr.ndim == 3 and arr.shape[-1] == 2 and arr.size == 8:
        arr = arr.reshape(4, 2)
    if arr.shape != (4, 2):
        raise ValueError(f"{name} must have shape (4, 2), got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains non-finite coordinates")
    return arr.astype(np.float32)


def _correspondence_rmse(a: np.ndarray, b: np.ndarray) -> float:
    diff = a.astype(np.float64) - b.astype(np.float64)
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))


def align_corners(previous, detected) -> np.ndarray:
    """Cyclically shift `detected` so corner i matches `previous` corner i.

    Only the four cyclic shifts are considered (winding is preserved; the
    corner order is never reversed). The shift with the minimum correspondence
    RMSE is returned. Does not call ``order_corners``.
    """
    previous = _as_corners(previous, "previous")
    detected = _as_corners(detected, "detected")
    best = detected
    best_rmse = np.inf
    for shift in range(4):
        rolled = np.roll(detected, -shift, axis=0)
        rmse = _correspondence_rmse(rolled, previous)
        if rmse < best_rmse:
            best, best_rmse = rolled, rmse
    return best.copy()


def _quad_is_usable(corners: np.ndarray) -> bool:
    """Reject degenerate / non-convex quads without using detection heuristics."""
    contour = corners.reshape(-1, 1, 2).astype(np.float32)
    if not cv2.isContourConvex(contour):
        return False
    x, y = corners[:, 0], corners[:, 1]
    area = 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    if abs(area) < 1.0:
        return False
    sides = np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)
    if not np.isfinite(sides).all() or float(sides.min()) < 1e-3:
        return False
    return True


def _map_outer_corners(previous: GridResult, corners: np.ndarray) -> np.ndarray:
    src = np.asarray(previous.corners, np.float32).reshape(4, 2)
    dst = np.asarray(corners, np.float32).reshape(4, 2)
    fallback = np.asarray(previous.outer_corners, np.float32).reshape(-1, 2).copy()
    try:
        h_delta = cv2.getPerspectiveTransform(src, dst)
    except cv2.error:
        return fallback
    if not np.isfinite(h_delta).all():
        return fallback
    try:
        outer = cv2.perspectiveTransform(fallback.reshape(-1, 1, 2), h_delta).reshape(-1, 2)
    except cv2.error:
        return fallback
    if not np.isfinite(outer).all():
        return fallback
    return outer.astype(np.float32)


def rebuild_grid_from_corners(
    gray: np.ndarray,
    corners,
    previous: GridResult,
    outer_corners=None,
) -> Optional[GridResult]:
    """Rebuild a ``GridResult`` from updated letter-area corners.

    Preserves ``rows``, ``cols``, ``cell_size``, ``neighbors``, and the paper
    ``bend`` from ``previous``. Recomputes ``H``, ``H_inv``, ``warped``, and ``centers``
    with the T2 destination convention. Does not call ``GridDetector.detect``
    and does not re-estimate grid size.
    """
    try:
        corners = _as_corners(corners, "corners")
    except ValueError:
        return None
    if not _quad_is_usable(corners):
        return None

    if gray is None or getattr(gray, "size", 0) == 0:
        return None
    gray = np.asarray(gray)
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    if gray.ndim != 2:
        return None

    rows, cols, cs = previous.rows, previous.cols, previous.cell_size
    if rows <= 0 or cols <= 0 or cs <= 0:
        return None
    dest_w, dest_h = cols * cs, rows * cs

    try:
        warped, homography = warp_quad(gray, corners, dest_w, dest_h, cv2.INTER_CUBIC)
    except cv2.error:
        return None
    if homography is None or not np.isfinite(homography).all():
        return None
    if abs(float(np.linalg.det(homography))) < 1e-12:
        return None

    try:
        h_inv = invert_homography(homography)
    except np.linalg.LinAlgError:
        return None
    if not np.isfinite(h_inv).all():
        return None

    bend = getattr(previous, "bend", None)
    try:
        if bend is not None:
            warped = warp_bent(gray, h_inv, bend, rows, cols, cs)
        centers = cell_centers(h_inv, rows, cols, cs, bend)
    except cv2.error:
        return None
    if not np.isfinite(centers).all():
        return None

    if outer_corners is None:
        outer = _map_outer_corners(previous, corners)
    else:
        try:
            outer = _as_corners(outer_corners, "outer_corners")
        except ValueError:
            return None

    return GridResult(
        rows=rows,
        cols=cols,
        corners=corners.astype(np.float32),
        outer_corners=outer,
        H=homography,
        H_inv=h_inv,
        cell_size=cs,
        warped=warped,
        centers=centers,
        neighbors=previous.neighbors,
        confidence=previous.confidence,
        coverage=previous.coverage,
        bend=bend,
    )


def _empty_inliers(n: int = 0) -> np.ndarray:
    return np.zeros((n,), dtype=bool)


def _empty_quad() -> np.ndarray:
    return np.zeros((4, 2), np.float32)


def _identity_h() -> np.ndarray:
    return np.eye(3, dtype=np.float64)


def _signed_area(quad: np.ndarray) -> float:
    x, y = np.asarray(quad, np.float64)[:, 0], np.asarray(quad, np.float64)[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _as_point_pairs(points, name: str) -> Optional[np.ndarray]:
    if points is None:
        return np.zeros((0, 2), np.float64)
    try:
        arr = np.asarray(points, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if arr.size == 0:
        return np.zeros((0, 2), np.float64)
    if arr.ndim == 3 and arr.shape[-1] == 2:
        arr = arr.reshape(-1, 2)
    if arr.ndim != 2 or arr.shape[1] != 2:
        return None
    return arr


def _failed_motion(
    n: int = 0,
    inliers: Optional[np.ndarray] = None,
    H_delta: Optional[np.ndarray] = None,
    reproj_median: float = 0.0,
) -> MotionResult:
    """Estimation or rebuild failed: no grid, no updated corners."""
    return MotionResult(
        H_delta=_identity_h() if H_delta is None else np.asarray(H_delta, np.float64).reshape(3, 3),
        inliers=_empty_inliers(n) if inliers is None else np.asarray(inliers, dtype=bool).reshape(-1),
        reproj_median=float(reproj_median),
        corners=_empty_quad(),
        outer_corners=_empty_quad(),
        grid=None,
    )


def _write_inliers(tracked: Optional[TrackedPoints], mask: np.ndarray) -> np.ndarray:
    mask = np.asarray(mask, dtype=bool).reshape(-1)
    if tracked is not None:
        tracked.inlier_mask = mask.copy()
    return mask


def _homography_is_usable(H: np.ndarray) -> bool:
    if H is None:
        return False
    try:
        arr = np.asarray(H, dtype=np.float64).reshape(3, 3)
    except (TypeError, ValueError):
        return False
    if not np.isfinite(arr).all():
        return False
    det = float(np.linalg.det(arr))
    if not np.isfinite(det) or abs(det) < 1e-12:
        return False
    return True


def _points_span_2d(points: np.ndarray) -> bool:
    """True if the point set is not coincident or collinear."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if pts.shape[0] < 4 or not np.isfinite(pts).all():
        return False
    centered = pts - pts.mean(axis=0)
    try:
        singular = np.linalg.svd(centered, compute_uv=False)
    except np.linalg.LinAlgError:
        return False
    if singular.size < 2:
        return False
    return float(singular[1]) > 1e-3 * max(float(singular[0]), 1.0)


def _map_points(points: np.ndarray, H: np.ndarray) -> Optional[np.ndarray]:
    pts = np.asarray(points, np.float32).reshape(-1, 1, 2)
    if pts.shape[0] == 0:
        return np.zeros((0, 2), np.float32)
    try:
        mapped = cv2.perspectiveTransform(pts, np.asarray(H, np.float64))
    except cv2.error:
        return None
    if mapped is None:
        return None
    out = np.asarray(mapped, np.float32).reshape(-1, 2)
    if not np.isfinite(out).all():
        return None
    return out


def _reproj_errors(prev: np.ndarray, curr: np.ndarray, H: np.ndarray) -> Optional[np.ndarray]:
    mapped = _map_points(prev, H)
    if mapped is None or mapped.shape[0] != curr.shape[0]:
        return None
    diff = mapped.astype(np.float64) - np.asarray(curr, np.float64).reshape(-1, 2)
    return np.linalg.norm(diff, axis=1)


@dataclass(frozen=True)
class MotionEstimatorConfig:
    """Named parameters for RANSAC homography estimation.

    Defaults match the approved T4 Task 3 starting values. Minimum inlier
    *count/ratio* for tracking confidence is Task 4 and is not applied here.
    """

    ransac_reproj_threshold: float = 3.0
    ransac_max_iters: int = 2000
    ransac_confidence: float = 0.995
    min_correspondences: int = 4

    def __post_init__(self) -> None:
        if self.ransac_reproj_threshold <= 0:
            raise ValueError("ransac_reproj_threshold must be > 0")
        if self.ransac_max_iters < 1:
            raise ValueError("ransac_max_iters must be >= 1")
        if not (0.0 < self.ransac_confidence <= 1.0):
            raise ValueError("ransac_confidence must be in (0, 1]")
        if self.min_correspondences < 4:
            raise ValueError("min_correspondences must be >= 4")


class MotionEstimator:
    """Estimate ``H_delta`` (prev image → curr image) and rebuild grid pose.

    Uses every ``TrackedPoints.prev`` / ``TrackedPoints.curr`` pair as RANSAC
    input. ``TrackedPoints.inlier_mask`` is not a pre-filter: Task 2 leaves it
    all-false, and geometric inliers are decided here. Optical-flow ``status``
    and forward-backward error stay separate from RANSAC inliers.

    ``align_corners`` is intentionally not applied to H_delta-transformed
    corners. Cyclic alignment is for matching a *re-detected* quad to a
    previous identity; applying it here would swap corner labels under
    rotation. Transformed corners keep their previous index (TL, TR, BR, BL).
    """

    def __init__(
        self,
        config: Optional[MotionEstimatorConfig] = None,
        **overrides: object,
    ) -> None:
        base = config or MotionEstimatorConfig()
        if overrides:
            allowed = {item.name for item in fields(MotionEstimatorConfig)}
            unknown = set(overrides) - allowed
            if unknown:
                raise TypeError(f"Unknown config fields: {sorted(unknown)}")
            self._config = MotionEstimatorConfig(**{**asdict(base), **overrides})
        else:
            self._config = base

    @property
    def config(self) -> MotionEstimatorConfig:
        return self._config

    def estimate(
        self,
        previous: GridResult,
        tracked: TrackedPoints,
        gray: np.ndarray,
    ) -> MotionResult:
        """Estimate motion and update ``previous`` into the current frame.

        Parameters
        ----------
        previous:
            Last accepted ``GridResult`` (letter-area ``corners`` in image space).
        tracked:
            Task 2 correspondences. All finite ``prev``/``curr`` pairs are used.
        gray:
            Current full-resolution grayscale (or BGR) frame used to rebuild
            the warped grid. Not used for homography estimation itself.

        Returns
        -------
        MotionResult
            On success, ``grid`` is a rebuilt ``GridResult`` with the same
            rows/cols/cell_size/neighbors, and ``corners`` / ``outer_corners``
            are ``H_delta`` applied to the previous quads in the same order.
            On failure, ``grid`` is None and corners are empty so a partial
            pose is never returned.
        """
        prev_pts, curr_pts, n_all = self._correspondences(tracked)
        if prev_pts is None:
            inliers = _write_inliers(tracked, _empty_inliers(0))
            return _failed_motion(inliers=inliers)

        finite = np.isfinite(prev_pts).all(axis=1) & np.isfinite(curr_pts).all(axis=1)
        n_finite = int(np.count_nonzero(finite))
        if n_finite < int(self._config.min_correspondences):
            inliers = _write_inliers(tracked, _empty_inliers(n_all))
            return _failed_motion(n=n_all, inliers=inliers)

        src = np.ascontiguousarray(prev_pts[finite], dtype=np.float64)
        dst = np.ascontiguousarray(curr_pts[finite], dtype=np.float64)
        if not _points_span_2d(src) or not _points_span_2d(dst):
            inliers = _write_inliers(tracked, _empty_inliers(n_all))
            return _failed_motion(n=n_all, inliers=inliers)
        try:
            H, ransac_mask = cv2.findHomography(
                src.reshape(-1, 1, 2),
                dst.reshape(-1, 1, 2),
                method=cv2.RANSAC,
                ransacReprojThreshold=float(self._config.ransac_reproj_threshold),
                maxIters=int(self._config.ransac_max_iters),
                confidence=float(self._config.ransac_confidence),
            )
        except cv2.error:
            inliers = _write_inliers(tracked, _empty_inliers(n_all))
            return _failed_motion(n=n_all, inliers=inliers)

        inliers = _empty_inliers(n_all)
        if ransac_mask is not None:
            inliers[finite] = np.asarray(ransac_mask).reshape(-1).astype(bool)
        n_in = int(np.count_nonzero(inliers))
        if (
            not _homography_is_usable(H)
            or n_in < 4
            or not _points_span_2d(prev_pts[inliers])
            or not _points_span_2d(curr_pts[inliers])
        ):
            inliers = _write_inliers(tracked, inliers)
            return _failed_motion(n=n_all, inliers=inliers)

        H = np.asarray(H, dtype=np.float64).reshape(3, 3)
        finite_errors = _reproj_errors(prev_pts[finite], curr_pts[finite], H)
        if finite_errors is None:
            inliers = _write_inliers(tracked, inliers)
            return _failed_motion(n=n_all, inliers=inliers, H_delta=H)
        inlier_errors = finite_errors[inliers[finite]]
        reproj_median = float(np.median(inlier_errors)) if inlier_errors.size else 0.0
        inliers = _write_inliers(tracked, inliers)

        updated = self._update_geometry(previous, H, gray)
        if updated is None:
            return _failed_motion(n=n_all, inliers=inliers, H_delta=H, reproj_median=reproj_median)
        corners, outer, grid = updated
        return MotionResult(
            H_delta=H,
            inliers=inliers.copy(),
            reproj_median=reproj_median,
            corners=corners,
            outer_corners=outer,
            grid=grid,
        )

    def _correspondences(self, tracked: Optional[TrackedPoints]):
        if tracked is None:
            return None, None, 0
        prev = _as_point_pairs(getattr(tracked, "prev", None), "prev")
        curr = _as_point_pairs(getattr(tracked, "curr", None), "curr")
        if prev is None or curr is None:
            return None, None, 0
        if prev.shape[0] != curr.shape[0]:
            return None, None, 0
        return prev, curr, int(prev.shape[0])

    def _update_geometry(
        self,
        previous: Optional[GridResult],
        H_delta: np.ndarray,
        gray: np.ndarray,
    ):
        if previous is None:
            return None
        try:
            prev_corners = _as_corners(previous.corners, "corners")
        except (ValueError, AttributeError):
            return None
        if not _quad_is_usable(prev_corners):
            return None

        corners = _map_points(prev_corners, H_delta)
        if corners is None or corners.shape != (4, 2):
            return None
        if not _quad_is_usable(corners):
            return None
        prev_area = _signed_area(prev_corners)
        new_area = _signed_area(corners)
        if prev_area == 0.0 or np.sign(prev_area) != np.sign(new_area):
            return None

        outer = None
        try:
            prev_outer = _as_corners(previous.outer_corners, "outer_corners")
        except (ValueError, AttributeError):
            prev_outer = None
        if prev_outer is not None:
            mapped_outer = _map_points(prev_outer, H_delta)
            if mapped_outer is not None and mapped_outer.shape == (4, 2) and np.isfinite(mapped_outer).all():
                outer = mapped_outer.astype(np.float32)

        grid = rebuild_grid_from_corners(gray, corners, previous, outer_corners=outer)
        if grid is None:
            return None
        return grid.corners, grid.outer_corners, grid
