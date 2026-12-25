"""Task 4 tracking validator: ok / hold / fail from motion quality."""
from __future__ import annotations

from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from ar_wordsearch.grid.cell_map import build_neighbor_map
from ar_wordsearch.grid.detection import GridResult
from ar_wordsearch.grid.perspective import invert_homography, warp_quad
from ar_wordsearch.tracking import (
    MotionResult,
    TrackedPoints,
    TrackingValidator,
    TrackingValidatorConfig,
    ValidationDecision,
)
from ar_wordsearch.tracking.models import ValidationResult


def _letter_corners() -> np.ndarray:
    # Full-res image coordinates; 320×320 letter-area, well above T2 min side.
    return np.float32([[80.0, 60.0], [400.0, 60.0], [400.0, 380.0], [80.0, 380.0]])


def _make_grid(corners=None, rows=8, cols=8, cell_size=32) -> GridResult:
    corners = _letter_corners() if corners is None else np.asarray(corners, np.float32).reshape(4, 2)
    gray = np.zeros((480, 520), np.uint8)
    dest_w, dest_h = cols * cell_size, rows * cell_size
    warped, homography = warp_quad(gray, corners, dest_w, dest_h, cv2.INTER_CUBIC)
    h_inv = invert_homography(homography)
    gx = (np.arange(cols) + 0.5) * cell_size - 0.5
    gy = (np.arange(rows) + 0.5) * cell_size - 0.5
    pts = np.stack(np.meshgrid(gx, gy), axis=-1).reshape(-1, 1, 2).astype(np.float32)
    centers = cv2.perspectiveTransform(pts, h_inv).reshape(rows, cols, 2)
    outer = corners + np.float32([[-20, -20], [20, -20], [20, 20], [-20, 20]])
    return GridResult(
        rows=rows,
        cols=cols,
        corners=corners.copy(),
        outer_corners=outer,
        H=homography,
        H_inv=h_inv,
        cell_size=cell_size,
        warped=warped,
        centers=centers,
        neighbors=build_neighbor_map(rows, cols),
        confidence=1.0,
        coverage=1.0,
    )


def _bilinear(corners: np.ndarray, u: float, v: float) -> np.ndarray:
    tl, tr, br, bl = np.asarray(corners, np.float64).reshape(4, 2)
    return (1.0 - u) * (1.0 - v) * tl + u * (1.0 - v) * tr + u * v * br + (1.0 - u) * v * bl


# right + 2*bottom: 0=TL, 1=TR, 2=BL, 3=BR
_QUAD_UV = {
    0: (0.12, 0.38, 0.12, 0.38),
    1: (0.62, 0.88, 0.12, 0.38),
    2: (0.12, 0.38, 0.62, 0.88),
    3: (0.62, 0.88, 0.62, 0.88),
}


def _points_in_quadrants(corners, quadrants, n_per=8) -> np.ndarray:
    pts = []
    side = int(np.ceil(np.sqrt(n_per)))
    for q in quadrants:
        u0, u1, v0, v1 = _QUAD_UV[q]
        us = np.linspace(u0, u1, side)
        vs = np.linspace(v0, v1, side)
        count = 0
        for v in vs:
            for u in us:
                if count >= n_per:
                    break
                pts.append(_bilinear(corners, float(u), float(v)))
                count += 1
    return np.asarray(pts, np.float32).reshape(-1, 2)


def _tracked(prev, curr=None, inliers=None, status=None) -> TrackedPoints:
    prev = np.asarray(prev, np.float32).reshape(-1, 2)
    curr = prev.copy() if curr is None else np.asarray(curr, np.float32).reshape(-1, 2)
    n = prev.shape[0]
    if inliers is None:
        mask = np.ones(n, dtype=bool)
    else:
        mask = np.asarray(inliers, dtype=bool).reshape(-1)
    if status is None:
        status_arr = np.ones(n, dtype=np.uint8)
    else:
        status_arr = np.asarray(status, dtype=np.uint8).reshape(-1)
        if status_arr.shape[0] != n:
            status_arr = np.ones(n, dtype=np.uint8)
    return TrackedPoints(
        prev=prev.copy(),
        curr=curr.copy(),
        status=status_arr,
        err=np.zeros(n, dtype=np.float32),
        fb_err=np.zeros(n, dtype=np.float32),
        inlier_mask=mask,
    )


def _motion(grid, tracked, H=None, reproj=0.0, inliers=None) -> MotionResult:
    H = np.eye(3, dtype=np.float64) if H is None else np.asarray(H, np.float64).reshape(3, 3)
    if inliers is None:
        inliers = np.asarray(tracked.inlier_mask, dtype=bool).reshape(-1)
    else:
        inliers = np.asarray(inliers, dtype=bool).reshape(-1)
    return MotionResult(
        H_delta=H,
        inliers=inliers,
        reproj_median=float(reproj),
        corners=np.asarray(grid.corners, np.float32).reshape(4, 2).copy(),
        outer_corners=np.asarray(grid.outer_corners, np.float32).reshape(4, 2).copy(),
        grid=grid,
    )


def _valid_track(quadrants=(0, 1, 2, 3), n_per=8, n_outliers=0):
    grid = _make_grid()
    inlier_pts = _points_in_quadrants(grid.corners, quadrants, n_per=n_per)
    if n_outliers:
        extra = _points_in_quadrants(grid.corners, (0, 1, 2, 3), n_per=max(1, n_outliers))
        extra = extra[:n_outliers]
        prev = np.vstack([inlier_pts, extra])
        mask = np.zeros(prev.shape[0], dtype=bool)
        mask[: inlier_pts.shape[0]] = True
    else:
        prev = inlier_pts
        mask = np.ones(prev.shape[0], dtype=bool)
    tracked = _tracked(prev, inliers=mask)
    motion = _motion(grid, tracked)
    return grid, tracked, motion


def _translation_H(dx, dy) -> np.ndarray:
    return np.array([[1.0, 0.0, dx], [0.0, 1.0, dy], [0.0, 0.0, 1.0]], np.float64)


def test_valid_motion_sufficient_inliers_and_spread_is_ok():
    _grid, tracked, motion = _valid_track()
    result = TrackingValidator().validate(motion, tracked, is_good=True)
    assert result.decision is ValidationDecision.OK
    assert result.n_points == tracked.prev.shape[0]
    assert result.n_inliers == int(np.count_nonzero(tracked.inlier_mask))
    assert result.n_inliers >= 16
    assert result.inlier_ratio == pytest.approx(1.0)
    assert result.reproj_median == pytest.approx(0.0, abs=1e-4)
    assert result.spread == pytest.approx(1.0)
    assert result.motion_px == pytest.approx(0.0, abs=1e-4)
    assert 0.0 <= result.confidence <= 1.0
    assert result.confidence > 0.5
    assert result.reason == "ok: tracking valid"


def test_missing_grid_fails_even_with_inliers_and_non_identity_h():
    grid, tracked, motion = _valid_track()
    motion.grid = None
    motion.H_delta = _translation_H(6.0, -3.0)
    motion.inliers[:] = True
    result = TrackingValidator().validate(motion, tracked, is_good=True)
    assert result.decision is ValidationDecision.FAIL
    assert result.reason.startswith("missing_grid")
    assert result.confidence == 0.0
    # Measurements are still reported from the correspondences.
    assert result.n_points == tracked.prev.shape[0]
    assert result.n_inliers == tracked.prev.shape[0]


def test_insufficient_inlier_count_fails():
    grid, tracked, motion = _valid_track(quadrants=(0, 1, 2, 3), n_per=3)
    assert tracked.prev.shape[0] == 12
    result = TrackingValidator().validate(motion, tracked, is_good=True)
    assert result.decision is ValidationDecision.FAIL
    assert result.n_inliers == 12
    assert result.inlier_ratio == pytest.approx(1.0)
    assert result.spread == pytest.approx(1.0)
    assert result.reason.startswith("insufficient_inliers")
    assert "12" in result.reason and "16" in result.reason


def test_insufficient_inlier_ratio_fails():
    # 16 inliers / 50 points = 0.32 < 0.40, but count meets the minimum.
    _grid, tracked, motion = _valid_track(quadrants=(0, 1, 2, 3), n_per=4, n_outliers=34)
    assert int(np.count_nonzero(tracked.inlier_mask)) == 16
    assert tracked.prev.shape[0] == 50
    result = TrackingValidator().validate(motion, tracked, is_good=True)
    assert result.decision is ValidationDecision.FAIL
    assert result.n_inliers == 16
    assert result.n_points == 50
    assert result.inlier_ratio == pytest.approx(0.32)
    assert result.reason.startswith("insufficient_inlier_ratio")


def test_excessive_median_reprojection_fails():
    grid, tracked, motion = _valid_track()
    tracked.curr = tracked.prev + np.float32([8.0, 0.0])
    motion.H_delta = np.eye(3, dtype=np.float64)
    motion.reproj_median = 0.0  # must be evaluated from correspondences, not trusted
    result = TrackingValidator().validate(motion, tracked, is_good=True)
    assert result.decision is ValidationDecision.FAIL
    assert result.reproj_median == pytest.approx(8.0, abs=1e-3)
    assert result.reason.startswith("excessive_reproj")
    assert result.spread == pytest.approx(1.0)
    assert result.n_inliers >= 16


def test_inliers_in_one_quadrant_fail():
    _grid, tracked, motion = _valid_track(quadrants=(0,), n_per=20)
    result = TrackingValidator().validate(motion, tracked, is_good=True)
    assert result.decision is ValidationDecision.FAIL
    assert result.n_inliers == 20
    assert result.spread == pytest.approx(0.25)
    assert result.reason.startswith("insufficient_spread")
    assert "1/4" in result.reason


def test_inliers_covering_three_quadrants_eligible_for_ok():
    _grid, tracked, motion = _valid_track(quadrants=(0, 1, 3), n_per=8)
    result = TrackingValidator().validate(motion, tracked, is_good=True)
    assert result.n_inliers == 24
    assert result.spread == pytest.approx(0.75)
    assert result.decision is ValidationDecision.OK
    assert not result.reason.startswith("insufficient_spread")


def test_non_finite_corners_fail():
    grid, tracked, motion = _valid_track()
    motion.grid.corners = np.full((4, 2), np.nan, np.float32)
    result = TrackingValidator().validate(motion, tracked, is_good=True)
    assert result.decision is ValidationDecision.FAIL
    assert result.reason.startswith("invalid_geometry")
    assert "non-finite" in result.reason


def test_degenerate_quadrilateral_fails():
    grid, tracked, motion = _valid_track()
    # Collinear corners: zero area, collapsed geometry.
    motion.grid.corners = np.float32([[0, 0], [40, 0], [80, 0], [120, 0]])
    result = TrackingValidator().validate(motion, tracked, is_good=True)
    assert result.decision is ValidationDecision.FAIL
    assert result.reason.startswith("invalid_geometry")


def test_bowtie_quadrilateral_fails():
    grid, tracked, motion = _valid_track()
    motion.grid.corners = np.float32([[0, 0], [100, 100], [100, 0], [0, 100]])
    result = TrackingValidator().validate(motion, tracked, is_good=True)
    assert result.decision is ValidationDecision.FAIL
    assert result.reason.startswith("invalid_geometry")


def test_valid_tracking_on_blurry_frame_holds():
    _grid, tracked, motion = _valid_track()
    result = TrackingValidator().validate(motion, tracked, is_good=False)
    assert result.decision is ValidationDecision.HOLD
    assert result.reason.startswith("blurry_frame")
    assert result.n_inliers >= 16
    assert result.spread == pytest.approx(1.0)
    assert result.confidence > 0.5


def test_invalid_tracking_on_blurry_frame_fails():
    grid, tracked, motion = _valid_track()
    motion.grid = None
    result = TrackingValidator().validate(motion, tracked, is_good=False)
    assert result.decision is ValidationDecision.FAIL
    assert result.reason.startswith("missing_grid")
    assert result.confidence == 0.0


def test_confidence_strong_versus_weak_tracking():
    _g1, tracked_strong, motion_strong = _valid_track(quadrants=(0, 1, 2, 3), n_per=10)
    strong = TrackingValidator().validate(motion_strong, tracked_strong, is_good=True)
    _g2, tracked_weak, motion_weak = _valid_track(quadrants=(0, 1, 3), n_per=6, n_outliers=6)
    # 18 inliers / 24 points = 0.75; nudge correspondences so reproj is worse.
    tracked_weak.curr = tracked_weak.prev.copy()
    tracked_weak.curr[tracked_weak.inlier_mask] += np.float32([2.4, 0.0])
    motion_weak.H_delta = np.eye(3, dtype=np.float64)
    weak = TrackingValidator().validate(motion_weak, tracked_weak, is_good=True)
    assert strong.decision is ValidationDecision.OK
    assert weak.decision is ValidationDecision.OK
    assert 0.0 <= weak.confidence <= 1.0
    assert 0.0 <= strong.confidence <= 1.0
    assert strong.confidence > weak.confidence + 0.1
    assert strong.n_inliers > weak.n_inliers
    assert strong.inlier_ratio > weak.inlier_ratio
    assert strong.reproj_median < weak.reproj_median
    assert strong.spread > weak.spread


def test_correspondence_and_inlier_mask_length_mismatch_fails():
    grid, tracked, motion = _valid_track()
    motion.inliers = np.ones(3, dtype=bool)
    tracked.inlier_mask = np.ones(3, dtype=bool)
    result = TrackingValidator().validate(motion, tracked, is_good=True)
    assert result.decision is ValidationDecision.FAIL
    assert result.reason.startswith("mask_length_mismatch")
    assert "correspondences=" in result.reason
    assert result.confidence == 0.0

    short_curr = TrackedPoints(
        prev=tracked.prev.copy(),
        curr=tracked.curr[:5].copy(),
        status=np.ones(tracked.prev.shape[0], dtype=np.uint8),
        err=np.zeros(tracked.prev.shape[0], dtype=np.float32),
        fb_err=np.zeros(tracked.prev.shape[0], dtype=np.float32),
        inlier_mask=np.ones(tracked.prev.shape[0], dtype=bool),
    )
    motion2 = _motion(grid, tracked)
    result2 = TrackingValidator().validate(motion2, short_curr, is_good=True)
    assert result2.decision is ValidationDecision.FAIL
    assert result2.reason.startswith("correspondence_length_mismatch")
    assert result2.confidence == 0.0


def test_ransac_mask_not_confused_with_lk_status():
    _grid, tracked, motion = _valid_track()
    tracked.status = np.zeros(tracked.prev.shape[0], dtype=np.uint8)
    tracked.fb_err = np.full(tracked.prev.shape[0], 99.0, dtype=np.float32)
    result = TrackingValidator().validate(motion, tracked, is_good=True)
    assert result.decision is ValidationDecision.OK
    assert result.n_points == tracked.prev.shape[0]
    assert result.n_inliers == int(np.count_nonzero(motion.inliers))


def test_prefers_motion_inliers_when_tracked_mask_length_differs():
    grid, tracked, motion = _valid_track()
    n = tracked.prev.shape[0]
    motion.inliers = np.ones(n, dtype=bool)
    tracked.inlier_mask = np.ones(3, dtype=bool)
    result = TrackingValidator().validate(motion, tracked, is_good=True)
    assert result.decision is ValidationDecision.OK
    assert result.n_inliers == n


def test_failure_reasons_are_deterministic():
    validator = TrackingValidator()
    grid, tracked, motion = _valid_track()
    motion.grid = None
    a = validator.validate(motion, tracked, is_good=True)
    b = validator.validate(motion, tracked, is_good=True)
    assert a.decision is b.decision is ValidationDecision.FAIL
    assert a.reason == b.reason
    assert a.n_inliers == b.n_inliers
    assert a.confidence == b.confidence


def test_motion_px_from_correspondences_and_read_threshold_is_named():
    grid, tracked, motion = _valid_track()
    dx, dy = 5.0, -2.0
    H = _translation_H(dx, dy)
    tracked.curr = tracked.prev + np.float32([dx, dy])
    motion.H_delta = H
    result = TrackingValidator().validate(motion, tracked, is_good=True)
    expected = float(np.hypot(dx, dy))
    assert result.motion_px == pytest.approx(expected, abs=1e-3)
    assert result.decision is ValidationDecision.OK
    cfg = TrackingValidatorConfig()
    assert cfg.max_read_motion_px == 10.0
    assert result.motion_px < cfg.max_read_motion_px


def test_is_good_accepts_frame_state_duck_type():
    _grid, tracked, motion = _valid_track()
    blurry = SimpleNamespace(is_good=False, sharpness=1.0)
    result = TrackingValidator().validate(motion, tracked, is_good=blurry)
    assert result.decision is ValidationDecision.HOLD


def test_config_overrides_change_inlier_gate():
    _grid, tracked, motion = _valid_track()
    result = TrackingValidator(min_inliers=100).validate(motion, tracked, is_good=True)
    assert result.decision is ValidationDecision.FAIL
    assert result.reason.startswith("insufficient_inliers")


def test_default_reproj_threshold_matches_task3_ransac():
    from ar_wordsearch.tracking.motion_estimator import MotionEstimatorConfig

    cfg = TrackingValidatorConfig()
    assert cfg.max_reproj_median == MotionEstimatorConfig().ransac_reproj_threshold
    assert cfg.min_inliers == 16
    assert cfg.min_inlier_ratio == pytest.approx(0.40)
    assert cfg.min_quadrants == 3


def test_validation_result_default_remains_fail_closed():
    result = ValidationResult()
    assert result.decision is ValidationDecision.FAIL
    assert result.confidence == 0.0
    assert result.reason == ""


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_inliers": 0},
        {"min_inlier_ratio": 1.5},
        {"max_reproj_median": 0.0},
        {"min_quadrants": 5},
        {"min_aspect": 4.0, "max_aspect": 1.0},
    ],
)
def test_config_rejects_invalid_thresholds(kwargs):
    with pytest.raises(ValueError):
        TrackingValidatorConfig(**kwargs)


@pytest.mark.parametrize(
    "bad_H",
    [
        np.full((3, 3), np.nan, np.float64),
        np.full((3, 3), np.inf, np.float64),
        np.zeros((3, 3), np.float64),
        np.eye(2, dtype=np.float64),
    ],
)
def test_invalid_h_delta_fails_with_non_finite_reproj_not_zero(bad_H):
    _grid, tracked, motion = _valid_track()
    motion.H_delta = bad_H
    motion.reproj_median = 0.0
    result = TrackingValidator().validate(motion, tracked, is_good=True)
    assert result.decision is ValidationDecision.FAIL
    assert result.reason.startswith("excessive_reproj")
    assert not np.isfinite(result.reproj_median)
    assert result.confidence == 0.0
    # Independent measurement must not collapse to the trusted field or 0.
    assert result.reproj_median != 0.0


def test_one_invalid_mapped_row_does_not_discard_valid_reproj_samples():
    _grid, tracked, motion = _valid_track()
    # Projective H ≈ identity on the letter area; sends x = -1/eps to infinity.
    eps = 1e-9
    H = np.array(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [eps, 0.0, 1.0]],
        dtype=np.float64,
    )
    vanish = np.float32([[-1.0 / eps, 200.0]])
    tracked.prev = np.vstack([tracked.prev, vanish])
    tracked.curr = np.vstack([tracked.curr, np.float32([[80.0, 200.0]])])
    n = tracked.prev.shape[0]
    tracked.inlier_mask = np.ones(n, dtype=bool)
    motion.inliers = np.ones(n, dtype=bool)
    motion.H_delta = H
    motion.reproj_median = 99.0

    result = TrackingValidator().validate(motion, tracked, is_good=True)
    assert result.decision is ValidationDecision.OK
    assert np.isfinite(result.reproj_median)
    # Letter-area identity pairs under this H move by ~eps * x pixels, not 99
    # and not NaN from dropping the whole set because one row is at infinity.
    letter_x = float(np.max(np.abs(_letter_corners()[:, 0])))
    assert result.reproj_median < max(0.05, 4.0 * eps * letter_x)
    assert result.confidence > 0.5


def test_nan_inf_mask_true_rows_do_not_count_as_inliers():
    _grid, tracked, motion = _valid_track()
    n_finite = int(tracked.prev.shape[0])
    poison_prev = np.array(
        [[np.nan, 10.0], [np.inf, 20.0], [30.0, -np.inf]],
        dtype=np.float32,
    )
    poison_curr = np.array(
        [[1000.0, 1000.0], [np.nan, 2.0], [3.0, np.inf]],
        dtype=np.float32,
    )
    tracked.prev = np.vstack([tracked.prev, poison_prev])
    tracked.curr = np.vstack([tracked.curr, poison_curr])
    n = tracked.prev.shape[0]
    tracked.inlier_mask = np.ones(n, dtype=bool)
    motion.inliers = np.ones(n, dtype=bool)

    result = TrackingValidator().validate(motion, tracked, is_good=True)
    assert result.decision is ValidationDecision.OK
    assert result.n_points == n_finite
    assert result.n_inliers == n_finite
    assert result.n_inliers <= result.n_points
    assert 0.0 <= result.inlier_ratio <= 1.0
    assert result.inlier_ratio == pytest.approx(1.0)


def test_n_inliers_never_exceeds_n_points_with_poisoned_mask():
    _grid, tracked, motion = _valid_track(quadrants=(0, 1, 2, 3), n_per=4)
    n_finite = int(tracked.prev.shape[0])
    tracked.prev = np.vstack([tracked.prev, np.array([[np.nan, np.nan]], np.float32)])
    tracked.curr = np.vstack([tracked.curr, np.array([[np.nan, np.nan]], np.float32)])
    mask = np.ones(tracked.prev.shape[0], dtype=bool)
    tracked.inlier_mask = mask
    motion.inliers = mask.copy()
    result = TrackingValidator().validate(motion, tracked, is_good=True)
    assert result.n_points == n_finite
    assert result.n_inliers <= result.n_points
    assert result.n_inliers == n_finite


def test_inlier_ratio_stays_in_unit_interval_with_non_finite_rows():
    _grid, tracked, motion = _valid_track(quadrants=(0, 1, 2, 3), n_per=4, n_outliers=8)
    tracked.prev = np.vstack(
        [tracked.prev, np.array([[np.inf, 0.0], [0.0, np.nan]], np.float32)]
    )
    tracked.curr = np.vstack(
        [tracked.curr, np.array([[1.0, 1.0], [2.0, 2.0]], np.float32)]
    )
    mask = np.ones(tracked.prev.shape[0], dtype=bool)
    tracked.inlier_mask = mask
    motion.inliers = mask.copy()
    result = TrackingValidator().validate(motion, tracked, is_good=True)
    assert 0.0 <= result.inlier_ratio <= 1.0
    assert result.n_inliers <= result.n_points
    assert result.inlier_ratio == pytest.approx(
        result.n_inliers / result.n_points if result.n_points else 0.0
    )


def test_non_finite_inliers_do_not_affect_spread_or_motion_px():
    _grid, tracked, motion = _valid_track()
    dx, dy = 4.0, -3.0
    tracked.curr = tracked.prev + np.float32([dx, dy])
    motion.H_delta = _translation_H(dx, dy)
    expected_motion = float(np.hypot(dx, dy))
    expected_spread = 1.0

    poison_prev = np.array([[np.nan, 0.0], [1e6, np.inf]], dtype=np.float32)
    poison_curr = np.array([[9e5, 9e5], [8e5, -8e5]], dtype=np.float32)
    tracked.prev = np.vstack([tracked.prev, poison_prev])
    tracked.curr = np.vstack([tracked.curr, poison_curr])
    mask = np.ones(tracked.prev.shape[0], dtype=bool)
    tracked.inlier_mask = mask
    motion.inliers = mask.copy()

    result = TrackingValidator().validate(motion, tracked, is_good=True)
    assert result.decision is ValidationDecision.OK
    assert result.spread == pytest.approx(expected_spread)
    assert result.motion_px == pytest.approx(expected_motion, abs=1e-3)


def test_every_fail_result_has_zero_confidence():
    validator = TrackingValidator()
    results = []

    g, tracked, motion = _valid_track()
    motion.grid = None
    results.append(validator.validate(motion, tracked, is_good=True))

    g, tracked, motion = _valid_track()
    motion.inliers = np.ones(3, dtype=bool)
    tracked.inlier_mask = np.ones(3, dtype=bool)
    results.append(validator.validate(motion, tracked, is_good=True))

    g, tracked, motion = _valid_track()
    motion.grid.corners = np.full((4, 2), np.nan, np.float32)
    results.append(validator.validate(motion, tracked, is_good=True))

    g, tracked, motion = _valid_track(quadrants=(0,), n_per=20)
    results.append(validator.validate(motion, tracked, is_good=True))

    g, tracked, motion = _valid_track(quadrants=(0, 1, 2, 3), n_per=3)
    results.append(validator.validate(motion, tracked, is_good=True))

    g, tracked, motion = _valid_track()
    motion.H_delta = np.full((3, 3), np.nan, np.float64)
    results.append(validator.validate(motion, tracked, is_good=True))

    g, tracked, motion = _valid_track()
    tracked.curr = tracked.prev + np.float32([8.0, 0.0])
    motion.H_delta = np.eye(3, dtype=np.float64)
    results.append(validator.validate(motion, tracked, is_good=True))

    assert results
    for result in results:
        assert result.decision is ValidationDecision.FAIL
        assert result.confidence == 0.0


def test_valid_hold_retains_geometric_confidence():
    _grid, tracked, motion = _valid_track()
    ok = TrackingValidator().validate(motion, tracked, is_good=True)
    hold = TrackingValidator().validate(motion, tracked, is_good=False)
    assert ok.decision is ValidationDecision.OK
    assert hold.decision is ValidationDecision.HOLD
    assert hold.confidence == pytest.approx(ok.confidence)
    assert hold.confidence > 0.5


def test_existing_valid_ok_case_remains_ok_after_fail_closed_fixes():
    _grid, tracked, motion = _valid_track()
    result = TrackingValidator().validate(motion, tracked, is_good=True)
    assert result.decision is ValidationDecision.OK
    assert result.n_inliers >= 16
    assert result.n_inliers <= result.n_points
    assert 0.0 <= result.inlier_ratio <= 1.0
    assert np.isfinite(result.reproj_median)
    assert result.confidence > 0.5
