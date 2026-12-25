"""Task 4: tracking validation and confidence.

Evaluates a ``MotionResult`` (and its correspondences). Does **not** estimate
motion, run optical flow, or rebuild the grid.

Decision order
--------------
1. Invalid or missing ``motion.grid`` → ``fail``.
2. Invalid geometry or insufficient spatial distribution → ``fail``.
3. Insufficient inliers, inlier ratio, or excessive median reprojection → ``fail``.
4. Otherwise, blurry frame (``is_good`` is false) → ``hold``.
5. Otherwise → ``ok``.

A non-identity ``H_delta`` or a high inlier ratio is never enough on its own.
Task 3's failure contract is ``grid is None``; that always yields ``fail``.

Coordinates are full-resolution image pixels (the same space as
``TrackedPoints`` and ``GridResult.corners``). ``small_gray`` is not used.

Confidence
----------
``ValidationResult.confidence`` is a deterministic scalar in ``[0, 1]``.
It is a weighted combination of inlier-count, inlier-ratio, reprojection, and
spatial-spread scores. Every ``fail`` decision reports confidence ``0.0``.
On ``hold`` / ``ok`` the score measures geometric tracking quality; blur does
not suppress it (a sharp geometry on a blurry frame can be high-confidence
``hold``). Independent reprojection never falls back to
``motion.reproj_median`` or ``0.0``: an unusable ``H_delta`` is non-finite
and fails the reprojection gate.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Optional, Tuple

import cv2
import numpy as np

from ar_wordsearch.grid.detection import GridResult
from ar_wordsearch.tracking.models import (
    MotionResult,
    TrackedPoints,
    ValidationDecision,
    ValidationResult,
)

# Matches MotionEstimatorConfig.ransac_reproj_threshold. Inliers are defined
# as points whose reprojection error is at most this value, so a median above
# it is inconsistent with a successful RANSAC homography.
_DEFAULT_MAX_REPROJ_MEDIAN = 3.0

# T2 ``quad_ok`` plausible-range constants (full-res letter-area pose).
_T2_MIN_SIDE_PX = 20.0
_T2_MIN_ASPECT = 0.3
_T2_MAX_ASPECT = 3.3
_T2_MIN_ANGLE_DEG = 30.0
_T2_MAX_ANGLE_DEG = 150.0

# Task 3 degenerate-area floor.
_TASK3_MIN_QUAD_AREA = 1.0


@dataclass(frozen=True)
class TrackingValidatorConfig:
    """Named thresholds for tracking validation.

    Defaults match the approved T4 roadmap and the Task 3 / T2 constants they
    are derived from. ``max_read_motion_px`` is reported for later READ
    gating; it is not a fail/hold criterion in this task.
    """

    min_inliers: int = 16
    min_inlier_ratio: float = 0.40
    max_reproj_median: float = _DEFAULT_MAX_REPROJ_MEDIAN
    min_quadrants: int = 3
    min_quad_area: float = _TASK3_MIN_QUAD_AREA
    min_side_px: float = _T2_MIN_SIDE_PX
    min_aspect: float = _T2_MIN_ASPECT
    max_aspect: float = _T2_MAX_ASPECT
    min_angle_deg: float = _T2_MIN_ANGLE_DEG
    max_angle_deg: float = _T2_MAX_ANGLE_DEG
    # Median inlier displacement (px) above which a later READ should wait.
    # ~half of OpticalFlowConfig.lk_win_size (21); not used for ok/hold/fail.
    max_read_motion_px: float = 10.0
    # Inlier-count score saturates at this count (3× roadmap min_inliers).
    inlier_count_ref: int = 48
    weight_inlier_count: float = 0.25
    weight_inlier_ratio: float = 0.25
    weight_reproj: float = 0.25
    weight_spread: float = 0.25

    def __post_init__(self) -> None:
        if self.min_inliers < 1:
            raise ValueError("min_inliers must be >= 1")
        if not (0.0 <= self.min_inlier_ratio <= 1.0):
            raise ValueError("min_inlier_ratio must be in [0, 1]")
        if self.max_reproj_median <= 0:
            raise ValueError("max_reproj_median must be > 0")
        if not (1 <= self.min_quadrants <= 4):
            raise ValueError("min_quadrants must be in [1, 4]")
        if self.min_quad_area <= 0:
            raise ValueError("min_quad_area must be > 0")
        if self.min_side_px <= 0:
            raise ValueError("min_side_px must be > 0")
        if self.min_aspect <= 0 or self.max_aspect <= 0:
            raise ValueError("aspect bounds must be > 0")
        if self.min_aspect > self.max_aspect:
            raise ValueError("min_aspect must be <= max_aspect")
        if self.min_angle_deg <= 0 or self.max_angle_deg <= 0:
            raise ValueError("angle bounds must be > 0")
        if self.min_angle_deg > self.max_angle_deg:
            raise ValueError("min_angle_deg must be <= max_angle_deg")
        if self.max_read_motion_px < 0:
            raise ValueError("max_read_motion_px must be >= 0")
        if self.inlier_count_ref < 1:
            raise ValueError("inlier_count_ref must be >= 1")
        for name in (
            "weight_inlier_count",
            "weight_inlier_ratio",
            "weight_reproj",
            "weight_spread",
        ):
            if float(getattr(self, name)) < 0:
                raise ValueError(f"{name} must be >= 0")
        if (
            self.weight_inlier_count
            + self.weight_inlier_ratio
            + self.weight_reproj
            + self.weight_spread
        ) <= 0:
            raise ValueError("at least one confidence weight must be > 0")


class TrackingValidator:
    """Decide ``ok`` / ``hold`` / ``fail`` from motion quality and blur."""

    def __init__(
        self,
        config: Optional[TrackingValidatorConfig] = None,
        **overrides: object,
    ) -> None:
        base = config or TrackingValidatorConfig()
        if overrides:
            allowed = {item.name for item in fields(TrackingValidatorConfig)}
            unknown = set(overrides) - allowed
            if unknown:
                raise TypeError(f"Unknown config fields: {sorted(unknown)}")
            self._config = TrackingValidatorConfig(**{**asdict(base), **overrides})
        else:
            self._config = base

    @property
    def config(self) -> TrackingValidatorConfig:
        return self._config

    def validate(
        self,
        motion: Optional[MotionResult],
        tracked: Optional[TrackedPoints] = None,
        is_good: bool = True,
    ) -> ValidationResult:
        """Evaluate ``motion`` against the configured quality gates.

        Parameters
        ----------
        motion:
            Task 3 result. ``grid is None`` is always ``fail``.
        tracked:
            Task 2 correspondences. After Task 3, ``inlier_mask`` is the
            RANSAC mask (not the Task 2 all-false placeholder). RANSAC
            inliers are taken from ``motion.inliers`` when its length matches
            the correspondences, otherwise from ``tracked.inlier_mask``.
            Optical-flow ``status`` / ``fb_err`` are not treated as inliers.
        is_good:
            ``FrameState.is_good`` (or the bool itself). False means blur:
            geometrically valid tracking becomes ``hold``, not ``ok``. A
            failed geometry result stays ``fail``.
        """
        good = _as_is_good(is_good)
        n_points, n_inliers, inlier_ratio, reproj_median, spread, motion_px, n_quads, metrics_reason = (
            self._measurements(motion, tracked)
        )
        geometric_confidence = self._confidence(
            n_inliers=n_inliers,
            inlier_ratio=inlier_ratio,
            reproj_median=reproj_median,
            n_quads=n_quads,
        )

        def _result(decision: ValidationDecision, reason: str) -> ValidationResult:
            # FAIL is always 0.0. HOLD/OK keep the geometric score; blur is not
            # a term in that formula.
            confidence = (
                0.0
                if decision is ValidationDecision.FAIL
                else geometric_confidence
            )
            return ValidationResult(
                decision=decision,
                n_points=n_points,
                n_inliers=n_inliers,
                inlier_ratio=inlier_ratio,
                reproj_median=reproj_median,
                spread=spread,
                motion_px=motion_px,
                reason=reason,
                confidence=confidence,
            )

        # 1. Invalid or missing motion/grid.
        if motion is None or motion.grid is None:
            return _result(
                ValidationDecision.FAIL,
                "missing_grid: motion.grid is None",
            )

        # Correspondence / mask contract failures are not a valid track.
        if metrics_reason is not None:
            return _result(ValidationDecision.FAIL, metrics_reason)

        # 2. Invalid geometry or insufficient spatial distribution.
        geo_reason = self._geometry_reason(motion)
        if geo_reason is not None:
            return _result(ValidationDecision.FAIL, geo_reason)
        if n_inliers > 0 and n_quads < int(self._config.min_quadrants):
            return _result(
                ValidationDecision.FAIL,
                (
                    f"insufficient_spread: inliers occupy {n_quads}/4 "
                    f"letter-area quadrants (need {self._config.min_quadrants})"
                ),
            )

        # 3. Inliers, ratio, reprojection.
        if n_inliers < int(self._config.min_inliers):
            return _result(
                ValidationDecision.FAIL,
                (
                    f"insufficient_inliers: {n_inliers} < "
                    f"{self._config.min_inliers}"
                ),
            )
        if inlier_ratio < float(self._config.min_inlier_ratio):
            return _result(
                ValidationDecision.FAIL,
                (
                    f"insufficient_inlier_ratio: {inlier_ratio:.4f} < "
                    f"{self._config.min_inlier_ratio:.4f}"
                ),
            )
        if not np.isfinite(reproj_median):
            return _result(
                ValidationDecision.FAIL,
                "excessive_reproj: independent median is non-finite",
            )
        if reproj_median > float(self._config.max_reproj_median):
            return _result(
                ValidationDecision.FAIL,
                (
                    f"excessive_reproj: median {reproj_median:.4f} px > "
                    f"{self._config.max_reproj_median:.4f}"
                ),
            )

        # 4. Blur → hold (do not treat as new recognition evidence).
        if not good:
            return _result(
                ValidationDecision.HOLD,
                "blurry_frame: valid pose, not for reading",
            )

        # 5. Otherwise ok.
        return _result(ValidationDecision.OK, "ok: tracking valid")

    def _measurements(
        self,
        motion: Optional[MotionResult],
        tracked: Optional[TrackedPoints],
    ):
        prev, curr, pair_reason = _correspondence_xy(tracked)
        nan = float("nan")
        if pair_reason is not None:
            return (0, 0, 0.0, nan, 0.0, 0.0, 0, pair_reason)

        finite = np.isfinite(prev).all(axis=1) & np.isfinite(curr).all(axis=1)
        n_points = int(np.count_nonzero(finite))
        n_all = int(prev.shape[0])

        mask, mask_reason = _ransac_inliers(motion, tracked, n_all)
        if mask_reason is not None:
            return (n_points, 0, 0.0, nan, 0.0, 0.0, 0, mask_reason)

        # Valid inliers are RANSAC-true AND finite correspondences (same index).
        valid = mask & finite if mask.shape[0] == finite.shape[0] else np.zeros((n_all,), dtype=bool)
        n_inliers = int(np.count_nonzero(valid))
        inlier_ratio = (float(n_inliers) / float(n_points)) if n_points > 0 else 0.0
        inlier_ratio = min(1.0, max(0.0, inlier_ratio))

        reproj_median = _median_reproj(prev, curr, valid, motion)
        motion_px = _median_motion_px(prev, curr, valid)
        n_quads, spread = self._spread(prev, curr, valid, motion)
        return (
            n_points,
            n_inliers,
            inlier_ratio,
            reproj_median,
            spread,
            motion_px,
            n_quads,
            None,
        )

    def _spread(
        self,
        prev: np.ndarray,
        curr: np.ndarray,
        mask: np.ndarray,
        motion: Optional[MotionResult],
    ) -> Tuple[int, float]:
        if mask.size == 0 or not np.any(mask):
            return 0, 0.0
        # Current-frame inlier locations in full-res image coordinates.
        pts = np.asarray(curr, np.float64).reshape(-1, 2)[mask]
        finite = np.isfinite(pts).all(axis=1)
        pts = pts[finite]
        if pts.shape[0] == 0:
            pts = np.asarray(prev, np.float64).reshape(-1, 2)[mask]
            finite = np.isfinite(pts).all(axis=1)
            pts = pts[finite]
        if pts.shape[0] == 0:
            return 0, 0.0
        corners = _pose_corners(motion)
        grid = motion.grid if motion is not None else None
        ids = _quadrant_ids(pts, corners, grid)
        occupied = {int(q) for q in ids if int(q) >= 0}
        n_quads = len(occupied)
        return n_quads, float(n_quads) / 4.0

    def _geometry_reason(self, motion: MotionResult) -> Optional[str]:
        corners = _pose_corners(motion)
        if corners is None:
            return "invalid_geometry: missing or malformed corners"
        issue = _quad_issue(corners, self._config)
        if issue is not None:
            return f"invalid_geometry: {issue}"
        return None

    def _confidence(
        self,
        n_inliers: int,
        inlier_ratio: float,
        reproj_median: float,
        n_quads: int,
    ) -> float:
        cfg = self._config
        count_score = min(1.0, float(n_inliers) / float(cfg.inlier_count_ref))
        ratio_score = min(1.0, max(0.0, float(inlier_ratio)))
        if not np.isfinite(reproj_median):
            reproj_score = 0.0
        else:
            reproj_score = min(
                1.0,
                max(0.0, 1.0 - float(reproj_median) / float(cfg.max_reproj_median)),
            )
        spread_score = min(1.0, max(0.0, float(n_quads) / 4.0))
        weights = np.array(
            [
                float(cfg.weight_inlier_count),
                float(cfg.weight_inlier_ratio),
                float(cfg.weight_reproj),
                float(cfg.weight_spread),
            ],
            dtype=np.float64,
        )
        scores = np.array(
            [count_score, ratio_score, reproj_score, spread_score],
            dtype=np.float64,
        )
        total_w = float(weights.sum())
        if total_w <= 0:
            return 0.0
        value = float(np.dot(weights, scores) / total_w)
        if not np.isfinite(value):
            return 0.0
        return float(min(1.0, max(0.0, value)))


def _as_is_good(is_good) -> bool:
    if hasattr(is_good, "is_good"):
        return bool(is_good.is_good)
    return bool(is_good)


def _as_xy(points, name: str) -> Optional[np.ndarray]:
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


def _correspondence_xy(
    tracked: Optional[TrackedPoints],
) -> Tuple[np.ndarray, np.ndarray, Optional[str]]:
    if tracked is None:
        empty = np.zeros((0, 2), np.float64)
        return empty, empty, None
    prev = _as_xy(getattr(tracked, "prev", None), "prev")
    curr = _as_xy(getattr(tracked, "curr", None), "curr")
    if prev is None or curr is None:
        return (
            np.zeros((0, 2), np.float64),
            np.zeros((0, 2), np.float64),
            "correspondence_length_mismatch: prev/curr are not (N, 2) point arrays",
        )
    if prev.shape[0] != curr.shape[0]:
        return (
            prev,
            curr,
            (
                "correspondence_length_mismatch: "
                f"prev={prev.shape[0]}, curr={curr.shape[0]}"
            ),
        )
    return prev, curr, None


def _ransac_inliers(
    motion: Optional[MotionResult],
    tracked: Optional[TrackedPoints],
    n: int,
) -> Tuple[np.ndarray, Optional[str]]:
    """RANSAC mask aligned with correspondence rows; not LK status / FB error."""
    if n == 0:
        return np.zeros((0,), dtype=bool), None
    candidates = []
    if motion is not None:
        raw = getattr(motion, "inliers", None)
        if raw is not None:
            arr = np.asarray(raw, dtype=bool).reshape(-1)
            candidates.append(("motion.inliers", arr))
    if tracked is not None:
        raw = getattr(tracked, "inlier_mask", None)
        if raw is not None:
            arr = np.asarray(raw, dtype=bool).reshape(-1)
            candidates.append(("tracked.inlier_mask", arr))
    for _name, arr in candidates:
        if arr.shape[0] == n:
            return arr.astype(bool, copy=True), None
    lengths = ", ".join(f"{name}={arr.shape[0]}" for name, arr in candidates) or "none"
    return (
        np.zeros((n,), dtype=bool),
        f"mask_length_mismatch: correspondences={n}, {lengths}",
    )


def _map_points(points: np.ndarray, H: np.ndarray) -> Optional[np.ndarray]:
    """Perspective-map rows; keep per-row alignment. Non-finite outputs stay.

    Returns None only when the transform itself fails. Callers must drop
    non-finite mapped rows themselves rather than treating one bad mapping
    as a failure of every correspondence.
    """
    pts = np.asarray(points, np.float32).reshape(-1, 1, 2)
    if pts.shape[0] == 0:
        return np.zeros((0, 2), np.float32)
    try:
        mapped = cv2.perspectiveTransform(pts, np.asarray(H, np.float64))
    except cv2.error:
        return None
    if mapped is None:
        return None
    return np.asarray(mapped, np.float32).reshape(-1, 2)


def _usable_h_delta(motion: Optional[MotionResult]) -> Optional[np.ndarray]:
    if motion is None:
        return None
    try:
        H = np.asarray(motion.H_delta, dtype=np.float64).reshape(3, 3)
    except (TypeError, ValueError, AttributeError):
        return None
    if not np.isfinite(H).all():
        return None
    det = float(np.linalg.det(H))
    if not np.isfinite(det) or abs(det) < 1e-12:
        return None
    return H


def _median_reproj(
    prev: np.ndarray,
    curr: np.ndarray,
    valid: np.ndarray,
    motion: Optional[MotionResult],
) -> float:
    """Median ‖H_delta·prev − curr‖ over valid inliers. NaN if unavailable.

    Never substitutes ``motion.reproj_median`` or ``0.0``.
    """
    nan = float("nan")
    if valid.size == 0 or not np.any(valid):
        return nan
    H = _usable_h_delta(motion)
    if H is None:
        return nan
    src = np.asarray(prev, np.float64).reshape(-1, 2)
    dst = np.asarray(curr, np.float64).reshape(-1, 2)
    if valid.shape[0] != src.shape[0] or valid.shape[0] != dst.shape[0]:
        return nan
    src_i = src[valid]
    dst_i = dst[valid]
    mapped = _map_points(src_i, H)
    if mapped is None or mapped.shape[0] != dst_i.shape[0]:
        return nan
    mapped64 = mapped.astype(np.float64)
    dst64 = np.asarray(dst_i, np.float64)
    ok = np.isfinite(mapped64).all(axis=1) & np.isfinite(dst64).all(axis=1)
    if not np.any(ok):
        return nan
    errors = np.linalg.norm(mapped64[ok] - dst64[ok], axis=1)
    return float(np.median(errors))


def _median_motion_px(
    prev: np.ndarray,
    curr: np.ndarray,
    valid: np.ndarray,
) -> float:
    src = np.asarray(prev, np.float64).reshape(-1, 2)
    dst = np.asarray(curr, np.float64).reshape(-1, 2)
    if src.shape[0] == 0 or valid.size == 0 or valid.shape[0] != src.shape[0]:
        return 0.0
    if not np.any(valid):
        return 0.0
    delta = dst[valid] - src[valid]
    ok = np.isfinite(delta).all(axis=1)
    if not np.any(ok):
        return 0.0
    return float(np.median(np.linalg.norm(delta[ok], axis=1)))


def _as_corners(points) -> Optional[np.ndarray]:
    try:
        arr = np.asarray(points, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if arr.ndim == 3 and arr.shape[-1] == 2 and arr.size == 8:
        arr = arr.reshape(4, 2)
    if arr.shape != (4, 2):
        return None
    return arr


def _pose_corners(motion: Optional[MotionResult]) -> Optional[np.ndarray]:
    if motion is None:
        return None
    grid = getattr(motion, "grid", None)
    if grid is not None:
        corners = _as_corners(getattr(grid, "corners", None))
        if corners is not None:
            return corners
    return _as_corners(getattr(motion, "corners", None))


def _signed_area(quad: np.ndarray) -> float:
    x, y = quad[:, 0], quad[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _quad_issue(corners: np.ndarray, cfg: TrackingValidatorConfig) -> Optional[str]:
    if not np.isfinite(corners).all():
        return "non-finite corner coordinates"
    contour = corners.reshape(-1, 1, 2).astype(np.float32)
    try:
        convex = bool(cv2.isContourConvex(contour))
    except cv2.error:
        convex = False
    if not convex:
        return "non-convex or degenerate quadrilateral"
    area = abs(_signed_area(corners))
    if not np.isfinite(area) or area < float(cfg.min_quad_area):
        return f"degenerate quadrilateral (area {area:.4f} < {cfg.min_quad_area})"
    sides = np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)
    if not np.isfinite(sides).all() or float(sides.min()) < float(cfg.min_side_px):
        return (
            f"collapsed side ({float(np.nanmin(sides)):.4f} px "
            f"< {cfg.min_side_px})"
        )
    top, right = float(sides[0]), float(sides[1])
    bottom, left = float(sides[2]), float(sides[3])
    horiz = max(top, bottom)
    vert = max(left, right)
    if horiz <= 0 or vert <= 0:
        return "collapsed side"
    if min(top, bottom) / max(top, bottom) < float(cfg.min_aspect):
        return "implausible opposite-side ratio"
    if min(left, right) / max(left, right) < float(cfg.min_aspect):
        return "implausible opposite-side ratio"
    aspect = (top + bottom) / (left + right)
    if aspect < float(cfg.min_aspect) or aspect > float(cfg.max_aspect):
        return (
            f"implausible aspect {aspect:.4f} "
            f"(T2 range [{cfg.min_aspect}, {cfg.max_aspect}])"
        )
    for i in range(4):
        a = corners[(i - 1) % 4] - corners[i]
        b = corners[(i + 1) % 4] - corners[i]
        na = float(np.linalg.norm(a))
        nb = float(np.linalg.norm(b))
        if na < 1e-12 or nb < 1e-12:
            return "collapsed corner angle"
        cosang = float(np.dot(a, b) / (na * nb))
        ang = float(np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0))))
        if ang < float(cfg.min_angle_deg) or ang > float(cfg.max_angle_deg):
            return (
                f"implausible corner angle {ang:.1f} deg "
                f"(T2 range [{cfg.min_angle_deg}, {cfg.max_angle_deg}])"
            )
    return None


def _quadrant_ids(
    points: np.ndarray,
    corners: Optional[np.ndarray],
    grid: Optional[GridResult],
) -> np.ndarray:
    """Map full-res image points to letter-area quadrant ids 0..3.

    Prefers warp-space quadrants via ``GridResult.H`` (image → warp) so
    perspective does not mix paper corners. Falls back to splitting about
    the letter-area centroid in full-res image coordinates. Never uses
    ``small_gray``.
    """
    n = int(points.shape[0])
    ids = np.full((n,), -1, dtype=int)
    if n == 0:
        return ids

    if grid is not None:
        try:
            H = np.asarray(grid.H, dtype=np.float64).reshape(3, 3)
            width = int(grid.cols) * int(grid.cell_size)
            height = int(grid.rows) * int(grid.cell_size)
        except (TypeError, ValueError, AttributeError):
            H, width, height = None, 0, 0
        if (
            H is not None
            and np.isfinite(H).all()
            and width > 0
            and height > 0
        ):
            mapped = _map_points(points, H)
            if mapped is not None:
                cx, cy = width / 2.0, height / 2.0
                finite = np.isfinite(mapped).all(axis=1)
                right = mapped[:, 0] >= cx
                bottom = mapped[:, 1] >= cy
                local = right.astype(int) + 2 * bottom.astype(int)
                ids[finite] = local[finite]
                if np.any(ids >= 0):
                    return ids

    origin = None
    if corners is not None and np.isfinite(corners).all() and corners.shape == (4, 2):
        origin = corners.mean(axis=0)
    else:
        finite_pts = points[np.isfinite(points).all(axis=1)]
        if finite_pts.shape[0] > 0:
            origin = finite_pts.mean(axis=0)
    if origin is None:
        return ids
    finite = np.isfinite(points).all(axis=1)
    right = points[:, 0] >= float(origin[0])
    bottom = points[:, 1] >= float(origin[1])
    local = right.astype(int) + 2 * bottom.astype(int)
    ids[finite] = local[finite]
    return ids
