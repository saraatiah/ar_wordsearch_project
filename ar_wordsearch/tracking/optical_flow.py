"""Task 2: Lucas–Kanade optical flow over the letter-area region.

Selects distinctive points inside ``GridResult.corners`` (not ``outer_corners``)
and tracks them between consecutive full-resolution grayscale frames. Point
coordinates stay in original-image space (``gray_enhanced``), never
``small_gray``. Motion estimation, RANSAC, and tracking validation are out of
scope.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from ar_wordsearch.grid.detection import GridResult
from ar_wordsearch.tracking.models import TrackedPoints


def _empty_points() -> np.ndarray:
    return np.zeros((0, 2), np.float32)


def _empty_tracked() -> TrackedPoints:
    return TrackedPoints()


# Room around the points for their movement between two frames. More than the
# largest movement the pyramid can follow (about 80 px).
_REGION_MARGIN = 160


@dataclass(frozen=True)
class OpticalFlowConfig:
    """Named parameters for feature selection and pyramid Lucas–Kanade.

    Defaults match the approved T4 Task 2 starting values.
    """

    max_points: int = 150
    quality_level: float = 0.01
    min_distance: Optional[float] = None
    min_distance_cell_frac: float = 0.3
    fallback_min_distance: float = 8.0
    block_size: int = 7
    mask_dilate_px: int = 3
    include_corners: bool = True
    include_lattice: bool = True
    lk_win_size: Tuple[int, int] = (21, 21)
    lk_max_level: int = 3
    lk_criteria_count: int = 30
    lk_criteria_eps: float = 0.01
    fb_threshold_px: float = 1.5
    max_err: Optional[float] = None

    def __post_init__(self) -> None:
        if self.max_points < 1:
            raise ValueError("max_points must be >= 1")
        if not (0.0 < self.quality_level <= 1.0):
            raise ValueError("quality_level must be in (0, 1]")
        if self.min_distance is not None and self.min_distance < 0:
            raise ValueError("min_distance must be >= 0")
        if self.min_distance_cell_frac <= 0:
            raise ValueError("min_distance_cell_frac must be > 0")
        if self.fallback_min_distance < 0:
            raise ValueError("fallback_min_distance must be >= 0")
        if self.block_size < 3 or self.block_size % 2 == 0:
            raise ValueError("block_size must be odd and >= 3")
        if self.mask_dilate_px < 0:
            raise ValueError("mask_dilate_px must be >= 0")
        if len(self.lk_win_size) != 2:
            raise ValueError("lk_win_size must be (width, height)")
        if any(int(s) < 3 or int(s) % 2 == 0 for s in self.lk_win_size):
            raise ValueError("lk_win_size values must be odd and >= 3")
        if self.lk_max_level < 0:
            raise ValueError("lk_max_level must be >= 0")
        if self.lk_criteria_count < 1:
            raise ValueError("lk_criteria_count must be >= 1")
        if self.lk_criteria_eps <= 0:
            raise ValueError("lk_criteria_eps must be > 0")
        if self.fb_threshold_px < 0:
            raise ValueError("fb_threshold_px must be >= 0")
        if self.max_err is not None and self.max_err < 0:
            raise ValueError("max_err must be >= 0")


class OpticalFlow:
    """Select and track letter-area points; reject invalid correspondences."""

    def __init__(
        self,
        config: Optional[OpticalFlowConfig] = None,
        **overrides: object,
    ) -> None:
        base = config or OpticalFlowConfig()
        if overrides:
            allowed = {item.name for item in fields(OpticalFlowConfig)}
            unknown = set(overrides) - allowed
            if unknown:
                raise TypeError(f"Unknown config fields: {sorted(unknown)}")
            self._config = OpticalFlowConfig(**{**asdict(base), **overrides})
        else:
            self._config = base

    @property
    def config(self) -> OpticalFlowConfig:
        return self._config

    def letter_area_mask(self, image_shape: Sequence[int], corners) -> np.ndarray:
        """uint8 mask from a dilated convex hull of letter-area corners."""
        height, width = int(image_shape[0]), int(image_shape[1])
        mask = np.zeros((height, width), np.uint8)
        try:
            pts = _as_quad_or_poly(corners, "corners")
        except ValueError:
            return mask
        hull = cv2.convexHull(pts.reshape(-1, 1, 2)).astype(np.int32)
        if hull is None or len(hull) < 3:
            return mask
        cv2.fillConvexPoly(mask, hull, 255)
        dilate = self._config.mask_dilate_px
        if dilate > 0:
            ksize = 2 * dilate + 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
            mask = cv2.dilate(mask, kernel)
        return mask

    def select_features(
        self,
        gray: np.ndarray,
        mask: Optional[np.ndarray] = None,
        grid: Optional[GridResult] = None,
    ) -> np.ndarray:
        """Select points in original-image coordinates inside the valid region.

        ``grid.corners`` defines the letter-area hull when ``grid`` is given.
        ``outer_corners`` is never used. If neither ``mask`` nor ``grid`` is
        provided, no region is known and an empty ``(0, 2)`` array is returned.
        """
        gray = _as_gray(gray, "gray")
        height, width = gray.shape
        region = self._region_mask(gray.shape, mask, grid)
        if region is None or not np.any(region):
            return _empty_points()

        min_distance = self._min_distance(grid)
        budget = self._config.max_points
        kept: List[List[float]] = []

        if grid is not None and self._config.include_corners:
            kept = _append_unique(
                kept,
                np.asarray(grid.corners, np.float32).reshape(-1, 2),
                min_distance,
                budget,
                region,
                width,
                height,
            )
        if grid is not None and self._config.include_lattice:
            lattice = _lattice_points(grid, budget)
            kept = _append_unique(
                kept, lattice, min_distance, budget, region, width, height
            )

        remaining = budget - len(kept)
        if remaining > 0:
            detected = _shi_tomasi(
                gray,
                region,
                remaining,
                self._config.quality_level,
                min_distance,
                self._config.block_size,
            )
            kept = _append_unique(
                kept, detected, min_distance, budget, region, width, height
            )

        if not kept:
            return _empty_points()
        return np.asarray(kept, dtype=np.float32).reshape(-1, 2)

    def track(
        self,
        prev_gray: np.ndarray,
        gray: np.ndarray,
        prev_points,
    ) -> TrackedPoints:
        """Track ``prev_points`` from ``prev_gray`` to ``gray``.

        Returns surviving correspondences as ``TrackedPoints`` in original-image
        coordinates. ``inlier_mask`` is left all-false; RANSAC is Task 3.
        """
        try:
            prev_gray = _as_gray(prev_gray, "prev_gray")
            gray = _as_gray(gray, "gray")
        except ValueError:
            return _empty_tracked()
        if prev_gray.shape != gray.shape:
            return _empty_tracked()

        try:
            prev = _as_point_list(prev_points, "prev_points")
        except ValueError:
            return _empty_tracked()
        if prev.shape[0] == 0:
            return _empty_tracked()

        height, width = gray.shape
        usable = _finite_in_bounds(prev, width, height)
        prev = prev[usable]
        if prev.shape[0] == 0:
            return _empty_tracked()

        lk_kwargs = self._lk_kwargs()
        # Only the part around the points is needed, and it is faster.
        x0, y0, x1, y1 = _region_around(prev, width, height)
        prev_gray, gray = prev_gray[y0:y1, x0:x1], gray[y0:y1, x0:x1]
        origin = np.float32([x0, y0])
        prev_cv = np.ascontiguousarray((prev - origin).reshape(-1, 1, 2), dtype=np.float32)
        try:
            next_cv, status, err = cv2.calcOpticalFlowPyrLK(
                prev_gray, gray, prev_cv, None, **lk_kwargs
            )
            back_cv, status_back, _err_back = cv2.calcOpticalFlowPyrLK(
                gray, prev_gray, next_cv, None, **lk_kwargs
            )
        except cv2.error:
            return _empty_tracked()
        if next_cv is None or status is None or back_cv is None or status_back is None:
            return _empty_tracked()

        curr = np.asarray(next_cv, dtype=np.float32).reshape(-1, 2) + origin
        back = np.asarray(back_cv, dtype=np.float32).reshape(-1, 2) + origin
        status = np.asarray(status, dtype=np.uint8).reshape(-1)
        status_back = np.asarray(status_back, dtype=np.uint8).reshape(-1)
        err = np.asarray(err if err is not None else np.zeros(len(prev)), np.float32).reshape(-1)
        fb_err = np.linalg.norm(back.astype(np.float64) - prev.astype(np.float64), axis=1)
        fb_err = fb_err.astype(np.float32)

        keep = (
            (status != 0)
            & (status_back != 0)
            & np.isfinite(curr).all(axis=1)
            & np.isfinite(err)
            & np.isfinite(fb_err)
            & _finite_in_bounds(curr, width, height)
            & (fb_err <= self._config.fb_threshold_px)
        )
        if self._config.max_err is not None:
            keep &= err <= self._config.max_err
        if not np.any(keep):
            return _empty_tracked()

        n = int(np.count_nonzero(keep))
        return TrackedPoints(
            prev=prev[keep].astype(np.float32, copy=True),
            curr=curr[keep].astype(np.float32, copy=True),
            status=np.ones(n, dtype=np.uint8),
            err=err[keep].astype(np.float32, copy=True),
            fb_err=fb_err[keep].astype(np.float32, copy=True),
            inlier_mask=np.zeros(n, dtype=bool),
        )

    def _region_mask(
        self,
        image_shape: Tuple[int, int],
        mask: Optional[np.ndarray],
        grid: Optional[GridResult],
    ) -> Optional[np.ndarray]:
        height, width = image_shape[:2]
        built = None
        if grid is not None:
            built = self.letter_area_mask(image_shape, grid.corners)
        given = None
        if mask is not None:
            given = _as_mask(mask, (height, width), "mask")
        if built is None and given is None:
            return None
        if built is None:
            return given
        if given is None:
            return built
        return cv2.bitwise_and(built, given)

    def _min_distance(self, grid: Optional[GridResult]) -> float:
        if self._config.min_distance is not None:
            return float(self._config.min_distance)
        if grid is None:
            return float(self._config.fallback_min_distance)
        cell = _apparent_cell_size(grid)
        if not np.isfinite(cell) or cell <= 0:
            return float(self._config.fallback_min_distance)
        return max(1.0, float(self._config.min_distance_cell_frac) * cell)

    def _lk_kwargs(self) -> dict:
        return dict(
            winSize=tuple(int(s) for s in self._config.lk_win_size),
            maxLevel=int(self._config.lk_max_level),
            criteria=(
                cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                int(self._config.lk_criteria_count),
                float(self._config.lk_criteria_eps),
            ),
        )


def _as_gray(image: np.ndarray, name: str) -> np.ndarray:
    if image is None or getattr(image, "size", 0) == 0:
        raise ValueError(f"{name} must be a non-empty image")
    arr = np.asarray(image)
    if arr.ndim == 3:
        if arr.shape[2] not in (1, 3, 4):
            raise ValueError(f"{name} must be grayscale or BGR")
        if arr.shape[2] == 1:
            arr = arr[:, :, 0]
        else:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be a 2D grayscale image")
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


def _as_mask(mask: np.ndarray, shape: Tuple[int, int], name: str) -> np.ndarray:
    arr = np.asarray(mask)
    if arr.shape[:2] != shape:
        raise ValueError(f"{name} must have shape {shape}, got {arr.shape}")
    if arr.ndim == 3:
        arr = arr[:, :, 0]
    if arr.ndim != 2:
        raise ValueError(f"{name} must be a 2D mask")
    return np.where(arr > 0, np.uint8(255), np.uint8(0))


def _as_quad_or_poly(points, name: str) -> np.ndarray:
    try:
        arr = np.asarray(points, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a numeric array of shape (N, 2)") from exc
    if arr.ndim == 3 and arr.shape[-1] == 2:
        arr = arr.reshape(-1, 2)
    if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] < 3:
        raise ValueError(f"{name} must have shape (N, 2) with N >= 3, got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains non-finite coordinates")
    return arr.astype(np.float32)


def _as_point_list(points, name: str) -> np.ndarray:
    if points is None:
        return _empty_points()
    try:
        arr = np.asarray(points, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a numeric array of shape (N, 2)") from exc
    if arr.size == 0:
        return _empty_points()
    if arr.ndim == 3 and arr.shape[-1] == 2:
        arr = arr.reshape(-1, 2)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"{name} must have shape (N, 2), got {arr.shape}")
    return arr.astype(np.float32, copy=False)


def _finite_in_bounds(points: np.ndarray, width: int, height: int) -> np.ndarray:
    x = points[:, 0]
    y = points[:, 1]
    return (
        np.isfinite(x)
        & np.isfinite(y)
        & (x >= 0.0)
        & (y >= 0.0)
        & (x < float(width))
        & (y < float(height))
    )


def _apparent_cell_size(grid: GridResult) -> float:
    corners = np.asarray(grid.corners, dtype=np.float64).reshape(4, 2)
    sides = np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)
    cols = max(int(grid.cols), 1)
    rows = max(int(grid.rows), 1)
    width = 0.5 * (sides[0] + sides[2]) / cols
    height = 0.5 * (sides[1] + sides[3]) / rows
    return float(0.5 * (width + height))


def _lattice_points(grid: GridResult, max_count: int) -> np.ndarray:
    """Cell centres and warp-space cell corners, in original-image coordinates."""
    parts: List[np.ndarray] = []
    centers = np.asarray(grid.centers, dtype=np.float32).reshape(-1, 2)
    if centers.size:
        parts.append(centers)
    rows, cols, cs = int(grid.rows), int(grid.cols), int(grid.cell_size)
    if rows > 0 and cols > 0 and cs > 0:
        gx = (np.arange(cols + 1) * cs - 0.5).astype(np.float32)
        gy = (np.arange(rows + 1) * cs - 0.5).astype(np.float32)
        warp_pts = np.stack(np.meshgrid(gx, gy), axis=-1).reshape(-1, 2)
        try:
            image_pts = grid.warp_to_image(warp_pts)
        except cv2.error:
            image_pts = _empty_points()
        if image_pts.size and np.isfinite(image_pts).all():
            parts.append(np.asarray(image_pts, dtype=np.float32).reshape(-1, 2))
    if not parts:
        return _empty_points()
    stacked = np.vstack(parts)
    if stacked.shape[0] <= max_count:
        return stacked
    step = int(np.ceil(stacked.shape[0] / float(max_count)))
    return stacked[::step][:max_count]


def _shi_tomasi(
    gray: np.ndarray,
    mask: np.ndarray,
    max_corners: int,
    quality_level: float,
    min_distance: float,
    block_size: int,
) -> np.ndarray:
    if max_corners < 1 or not np.any(mask):
        return _empty_points()
    detected = cv2.goodFeaturesToTrack(
        gray,
        maxCorners=int(max_corners),
        qualityLevel=float(quality_level),
        minDistance=max(float(min_distance), 0.0),
        mask=mask,
        blockSize=int(block_size),
        useHarrisDetector=False,
    )
    if detected is None or len(detected) == 0:
        return _empty_points()
    return np.asarray(detected, dtype=np.float32).reshape(-1, 2)


def _append_unique(
    kept: List[List[float]],
    candidates: np.ndarray,
    min_distance: float,
    max_count: int,
    mask: np.ndarray,
    width: int,
    height: int,
) -> List[List[float]]:
    if candidates is None or np.asarray(candidates).size == 0 or max_count <= 0:
        return kept
    pts = np.asarray(candidates, dtype=np.float32).reshape(-1, 2)
    min_sq = float(min_distance) * float(min_distance)
    existing = np.asarray(kept, dtype=np.float64).reshape(-1, 2) if kept else None
    for x, y in pts:
        if len(kept) >= max_count:
            break
        xf, yf = float(x), float(y)
        if not np.isfinite(xf) or not np.isfinite(yf):
            continue
        if xf < 0.0 or yf < 0.0 or xf >= width or yf >= height:
            continue
        ix = min(max(int(round(xf)), 0), width - 1)
        iy = min(max(int(round(yf)), 0), height - 1)
        if mask[iy, ix] == 0:
            continue
        if existing is not None and existing.size:
            delta = existing - (xf, yf)
            if np.min(delta[:, 0] * delta[:, 0] + delta[:, 1] * delta[:, 1]) < min_sq:
                continue
        kept.append([xf, yf])
        existing = np.asarray(kept, dtype=np.float64)
    return kept


def _region_around(points: np.ndarray, width: int, height: int):
    """(x0, y0, x1, y1) of the points plus a margin, inside the image.

    The origin is a multiple of 16, so the pyramid samples the same pixels as
    the pyramid of the whole image.
    """
    low = np.maximum(points.min(axis=0) - _REGION_MARGIN, 0).astype(int) // 16 * 16
    high = np.ceil(points.max(axis=0)).astype(int) + _REGION_MARGIN
    return int(low[0]), int(low[1]), min(width, int(high[0])), min(height, int(high[1]))
