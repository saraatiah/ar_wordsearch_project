"""Task 3 motion estimation: RANSAC homography and grid geometry update."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from ar_wordsearch.grid.cell_map import build_neighbor_map
from ar_wordsearch.grid.detection import GridDetector, GridResult
from ar_wordsearch.grid.frame import order_corners
from ar_wordsearch.grid.perspective import destination_rect, invert_homography, warp_quad
from ar_wordsearch.tracking import (
    MotionEstimator,
    MotionEstimatorConfig,
    MotionResult,
    TrackedPoints,
)
from ar_wordsearch.tracking.motion_estimator import rebuild_grid_from_corners


def _signed_area(quad: np.ndarray) -> float:
    x, y = quad[:, 0], quad[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _textured_letter_area(h=240, w=320, seed=0):
    rng = np.random.default_rng(seed)
    img = np.full((h, w), 210, np.uint8)
    x0, y0, x1, y1 = 50, 40, 250, 200
    roi = img[y0:y1, x0:x1]
    roi[:] = 200 - rng.integers(0, 40, roi.shape, dtype=np.uint8)
    for r in range(6):
        for c in range(8):
            ch = chr(65 + (r * 3 + c) % 26)
            cv2.putText(
                img,
                ch,
                (x0 + 8 + c * 24, y0 + 24 + r * 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                15,
                2,
                cv2.LINE_AA,
            )
    corners = np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    outer = np.float32([[20, 12], [w - 20, 12], [w - 20, h - 12], [20, h - 12]])
    return img, corners, outer


def _make_grid(gray, corners, outer=None, rows=8, cols=8, cell_size=32) -> GridResult:
    dest_w, dest_h = cols * cell_size, rows * cell_size
    warped, homography = warp_quad(gray, corners, dest_w, dest_h, cv2.INTER_CUBIC)
    h_inv = invert_homography(homography)
    gx = (np.arange(cols) + 0.5) * cell_size - 0.5
    gy = (np.arange(rows) + 0.5) * cell_size - 0.5
    pts = np.stack(np.meshgrid(gx, gy), axis=-1).reshape(-1, 1, 2).astype(np.float32)
    centers = cv2.perspectiveTransform(pts, h_inv).reshape(rows, cols, 2)
    if outer is None:
        outer = corners + np.float32([[-15, -15], [15, -15], [15, 15], [-15, 15]])
    return GridResult(
        rows=rows,
        cols=cols,
        corners=np.asarray(corners, np.float32).reshape(4, 2),
        outer_corners=np.asarray(outer, np.float32).reshape(4, 2),
        H=homography,
        H_inv=h_inv,
        cell_size=cell_size,
        warped=warped,
        centers=centers,
        neighbors=build_neighbor_map(rows, cols),
        confidence=1.0,
        coverage=1.0,
    )


def _lattice_points(grid: GridResult, n: int = 40, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pts = grid.centers.reshape(-1, 2).astype(np.float64)
    corners = np.asarray(grid.corners, np.float64).reshape(4, 2)
    stacked = np.vstack([pts, corners])
    if stacked.shape[0] > n:
        idx = rng.choice(stacked.shape[0], size=n, replace=False)
        stacked = stacked[idx]
    return stacked.astype(np.float32)


def _apply_H(points: np.ndarray, H: np.ndarray) -> np.ndarray:
    mapped = cv2.perspectiveTransform(
        np.asarray(points, np.float32).reshape(-1, 1, 2),
        np.asarray(H, np.float64),
    )
    return mapped.reshape(-1, 2).astype(np.float32)


def _tracked_from_H(prev_pts: np.ndarray, H: np.ndarray, inlier_mask=None) -> TrackedPoints:
    prev = np.asarray(prev_pts, np.float32).reshape(-1, 2)
    curr = _apply_H(prev, H)
    n = prev.shape[0]
    if inlier_mask is None:
        inlier_mask = np.zeros(n, dtype=bool)
    return TrackedPoints(
        prev=prev.copy(),
        curr=curr.copy(),
        status=np.ones(n, dtype=np.uint8),
        err=np.zeros(n, dtype=np.float32),
        fb_err=np.zeros(n, dtype=np.float32),
        inlier_mask=np.asarray(inlier_mask, dtype=bool).reshape(n),
    )


def _translation_H(dx, dy) -> np.ndarray:
    return np.array([[1.0, 0.0, dx], [0.0, 1.0, dy], [0.0, 0.0, 1.0]], np.float64)


def _scale_H(cx, cy, s) -> np.ndarray:
    return np.array(
        [[s, 0.0, cx * (1.0 - s)], [0.0, s, cy * (1.0 - s)], [0.0, 0.0, 1.0]],
        np.float64,
    )


def _rotation_H(cx, cy, deg) -> np.ndarray:
    M = cv2.getRotationMatrix2D((float(cx), float(cy)), float(deg), 1.0)
    H = np.eye(3, dtype=np.float64)
    H[:2] = M
    return H


def _perspective_H(corners: np.ndarray) -> np.ndarray:
    src = np.asarray(corners, np.float32).reshape(4, 2)
    dst = src.copy()
    dst[0] += np.float32([8.0, 6.0])
    dst[1] += np.float32([-12.0, 4.0])
    dst[2] += np.float32([-6.0, -10.0])
    dst[3] += np.float32([10.0, -5.0])
    return cv2.getPerspectiveTransform(src, dst)


def _warp_gray(gray: np.ndarray, H: np.ndarray) -> np.ndarray:
    h, w = gray.shape[:2]
    return cv2.warpPerspective(
        gray,
        np.asarray(H, np.float64),
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=210,
    )


def _assert_success(motion: MotionResult, previous: GridResult) -> None:
    assert isinstance(motion, MotionResult)
    assert motion.grid is not None
    assert motion.H_delta.shape == (3, 3)
    assert np.isfinite(motion.H_delta).all()
    assert abs(float(np.linalg.det(motion.H_delta))) > 1e-8
    assert motion.corners.shape == (4, 2)
    assert motion.outer_corners.shape == (4, 2)
    assert np.allclose(motion.corners, motion.grid.corners)
    assert np.allclose(motion.outer_corners, motion.grid.outer_corners)
    assert (motion.grid.rows, motion.grid.cols, motion.grid.cell_size) == (
        previous.rows,
        previous.cols,
        previous.cell_size,
    )
    assert motion.grid.neighbors == previous.neighbors
    assert motion.grid.neighbors is previous.neighbors


def _assert_failure(motion: MotionResult) -> None:
    assert isinstance(motion, MotionResult)
    assert motion.grid is None
    assert motion.corners.shape == (4, 2)
    assert motion.outer_corners.shape == (4, 2)
    assert np.allclose(motion.corners, 0.0)
    assert np.allclose(motion.outer_corners, 0.0)


def test_synthetic_translation():
    gray, corners, outer = _textured_letter_area(seed=1)
    grid = _make_grid(gray, corners, outer)
    H = _translation_H(12.0, -7.0)
    pts = _lattice_points(grid, n=48, seed=1)
    tracked = _tracked_from_H(pts, H)
    curr_gray = _warp_gray(gray, H)
    motion = MotionEstimator().estimate(grid, tracked, curr_gray)
    _assert_success(motion, grid)
    assert np.all(motion.inliers)
    mapped = _apply_H(grid.corners, H)
    assert np.allclose(motion.corners, mapped, atol=0.25)
    mapped_outer = _apply_H(grid.outer_corners, H)
    assert np.allclose(motion.outer_corners, mapped_outer, atol=0.25)
    disp = motion.corners - grid.corners
    assert abs(float(np.median(disp[:, 0])) - 12.0) < 0.25
    assert abs(float(np.median(disp[:, 1])) + 7.0) < 0.25


def test_synthetic_rotation():
    gray, corners, outer = _textured_letter_area(seed=2)
    grid = _make_grid(gray, corners, outer)
    cx, cy = float(np.mean(corners[:, 0])), float(np.mean(corners[:, 1]))
    H = _rotation_H(cx, cy, 28.0)
    pts = _lattice_points(grid, n=48, seed=2)
    tracked = _tracked_from_H(pts, H)
    motion = MotionEstimator().estimate(grid, tracked, _warp_gray(gray, H))
    _assert_success(motion, grid)
    assert np.allclose(motion.corners, _apply_H(grid.corners, H), atol=0.4)
    assert np.sign(_signed_area(motion.corners)) == np.sign(_signed_area(grid.corners))


def test_synthetic_scaling():
    gray, corners, outer = _textured_letter_area(seed=3)
    grid = _make_grid(gray, corners, outer)
    cx, cy = float(np.mean(corners[:, 0])), float(np.mean(corners[:, 1]))
    H = _scale_H(cx, cy, 1.22)
    pts = _lattice_points(grid, n=48, seed=3)
    tracked = _tracked_from_H(pts, H)
    motion = MotionEstimator().estimate(grid, tracked, _warp_gray(gray, H))
    _assert_success(motion, grid)
    assert np.allclose(motion.corners, _apply_H(grid.corners, H), atol=0.35)
    old_w = np.linalg.norm(grid.corners[1] - grid.corners[0])
    new_w = np.linalg.norm(motion.corners[1] - motion.corners[0])
    assert abs(new_w / old_w - 1.22) < 0.02


def test_synthetic_perspective():
    gray, corners, outer = _textured_letter_area(seed=4)
    grid = _make_grid(gray, corners, outer)
    H = _perspective_H(grid.corners)
    pts = _lattice_points(grid, n=48, seed=4)
    tracked = _tracked_from_H(pts, H)
    motion = MotionEstimator().estimate(grid, tracked, _warp_gray(gray, H))
    _assert_success(motion, grid)
    assert np.allclose(motion.corners, _apply_H(grid.corners, H), atol=0.5)
    affine_ratio = np.linalg.norm(H[2, :2])
    assert affine_ratio > 1e-6


def test_ransac_rejects_outlier_correspondences():
    gray, corners, outer = _textured_letter_area(seed=5)
    grid = _make_grid(gray, corners, outer)
    H = _translation_H(9.0, 4.0)
    pts = _lattice_points(grid, n=40, seed=5)
    tracked = _tracked_from_H(pts, H)
    n_out = 10
    rng = np.random.default_rng(5)
    tracked.curr[-n_out:] = rng.uniform(0, 300, size=(n_out, 2)).astype(np.float32)
    # Task 2 leaves inlier_mask False; even a wrong pre-mask must be ignored.
    tracked.inlier_mask[:] = False
    tracked.inlier_mask[-n_out:] = True
    motion = MotionEstimator().estimate(grid, tracked, _warp_gray(gray, H))
    _assert_success(motion, grid)
    assert motion.inliers.shape == (pts.shape[0],)
    assert int(motion.inliers[:-n_out].sum()) >= 24
    assert int(motion.inliers[-n_out:].sum()) <= 1
    assert not np.any(tracked.inlier_mask[-n_out:] & ~motion.inliers[-n_out:])
    assert np.allclose(motion.corners, _apply_H(grid.corners, H), atol=0.6)
    assert motion.reproj_median < 1.0


@pytest.mark.parametrize("n", [0, 1, 2, 3])
def test_insufficient_correspondences(n):
    gray, corners, outer = _textured_letter_area()
    grid = _make_grid(gray, corners, outer)
    pts = _lattice_points(grid, n=8, seed=6)[:n] if n else np.zeros((0, 2), np.float32)
    H = _translation_H(5.0, 2.0)
    tracked = _tracked_from_H(pts, H) if n else TrackedPoints()
    motion = MotionEstimator().estimate(grid, tracked, gray)
    _assert_failure(motion)
    assert motion.inliers.shape == (n,)
    assert not np.any(motion.inliers)
    assert np.allclose(motion.H_delta, np.eye(3))


def test_degenerate_collinear_correspondences():
    gray, corners, outer = _textured_letter_area(seed=7)
    grid = _make_grid(gray, corners, outer)
    xs = np.linspace(60, 240, 20, dtype=np.float32)
    prev = np.stack([xs, np.full_like(xs, 80.0)], axis=1)
    curr = prev + np.float32([3.0, 0.0])
    n = prev.shape[0]
    tracked = TrackedPoints(
        prev=prev,
        curr=curr,
        status=np.ones(n, np.uint8),
        err=np.zeros(n, np.float32),
        fb_err=np.zeros(n, np.float32),
        inlier_mask=np.zeros(n, dtype=bool),
    )
    motion = MotionEstimator().estimate(grid, tracked, gray)
    _assert_failure(motion)
    assert motion.grid is None


def test_invalid_homography_rejected(monkeypatch):
    gray, corners, outer = _textured_letter_area(seed=8)
    grid = _make_grid(gray, corners, outer)
    pts = _lattice_points(grid, n=20, seed=8)
    tracked = _tracked_from_H(pts, _translation_H(4.0, 1.0))
    singular = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]], np.float64)

    def fake_findHomography(*_args, **_kwargs):
        mask = np.ones((pts.shape[0], 1), np.uint8)
        return singular, mask

    monkeypatch.setattr(cv2, "findHomography", fake_findHomography)
    motion = MotionEstimator().estimate(grid, tracked, gray)
    _assert_failure(motion)
    assert not np.any(motion.inliers) or motion.grid is None


def test_findHomography_none_is_failure(monkeypatch):
    gray, corners, outer = _textured_letter_area(seed=8)
    grid = _make_grid(gray, corners, outer)
    pts = _lattice_points(grid, n=16, seed=8)
    tracked = _tracked_from_H(pts, _translation_H(2.0, 2.0))

    def fake_findHomography(*_args, **_kwargs):
        return None, None

    monkeypatch.setattr(cv2, "findHomography", fake_findHomography)
    motion = MotionEstimator().estimate(grid, tracked, gray)
    _assert_failure(motion)


def test_nonfinite_and_invalid_input_points():
    gray, corners, outer = _textured_letter_area(seed=9)
    grid = _make_grid(gray, corners, outer)
    H = _translation_H(6.0, 3.0)
    good = _lattice_points(grid, n=24, seed=9)
    good_curr = _apply_H(good, H)
    bad = np.float32([[np.nan, 10], [20, np.inf], [np.nan, np.nan], [-np.inf, 4]])
    n = good.shape[0] + bad.shape[0]
    tracked = TrackedPoints(
        prev=np.vstack([good, bad]),
        curr=np.vstack([good_curr, bad]),
        status=np.ones(n, np.uint8),
        err=np.zeros(n, np.float32),
        fb_err=np.zeros(n, np.float32),
        inlier_mask=np.zeros(n, dtype=bool),
    )
    motion = MotionEstimator().estimate(grid, tracked, _warp_gray(gray, H))
    _assert_success(motion, grid)
    assert motion.inliers.shape == (n,)
    assert not np.any(motion.inliers[-4:])
    assert int(motion.inliers[:-4].sum()) >= 16

    empty = MotionEstimator().estimate(grid, None, gray)
    _assert_failure(empty)

    mismatched = TrackedPoints(
        prev=good[:8],
        curr=good[:5],
        status=np.ones(8, np.uint8),
        err=np.zeros(8, np.float32),
        fb_err=np.zeros(8, np.float32),
        inlier_mask=np.zeros(8, dtype=bool),
    )
    _assert_failure(MotionEstimator().estimate(grid, mismatched, gray))


def test_transformation_direction_previous_to_current():
    gray, corners, outer = _textured_letter_area(seed=10)
    grid = _make_grid(gray, corners, outer)
    H = _translation_H(11.0, -5.0)
    pts = _lattice_points(grid, n=36, seed=10)
    tracked = _tracked_from_H(pts, H)
    motion = MotionEstimator().estimate(grid, tracked, _warp_gray(gray, H))
    _assert_success(motion, grid)
    forward = _apply_H(tracked.prev[motion.inliers], motion.H_delta)
    assert np.allclose(forward, tracked.curr[motion.inliers], atol=0.5)
    reverse = _apply_H(tracked.curr[motion.inliers], motion.H_delta)
    assert not np.allclose(reverse, tracked.prev[motion.inliers], atol=2.0)
    H_inv = np.linalg.inv(motion.H_delta)
    back = _apply_H(tracked.curr[motion.inliers], H_inv)
    assert np.allclose(back, tracked.prev[motion.inliers], atol=0.5)


def test_corners_and_outer_corners_both_transformed():
    gray, corners, outer = _textured_letter_area(seed=11)
    grid = _make_grid(gray, corners, outer)
    H = _perspective_H(grid.corners)
    pts = _lattice_points(grid, n=40, seed=11)
    tracked = _tracked_from_H(pts, H)
    prev_corners = grid.corners.copy()
    prev_outer = grid.outer_corners.copy()
    motion = MotionEstimator().estimate(grid, tracked, _warp_gray(gray, H))
    _assert_success(motion, grid)
    assert np.allclose(motion.corners, _apply_H(prev_corners, H), atol=0.5)
    assert np.allclose(motion.outer_corners, _apply_H(prev_outer, H), atol=0.5)
    assert not np.allclose(motion.corners, prev_corners)
    assert not np.allclose(motion.outer_corners, prev_outer)
    assert np.allclose(grid.corners, prev_corners)
    assert np.allclose(grid.outer_corners, prev_outer)


def test_corner_correspondence_and_winding_preserved_under_90deg():
    gray, corners, outer = _textured_letter_area(seed=12)
    grid = _make_grid(gray, corners, outer)
    cx, cy = float(np.mean(corners[:, 0])), float(np.mean(corners[:, 1]))
    H = _rotation_H(cx, cy, 90.0)
    pts = _lattice_points(grid, n=48, seed=12)
    tracked = _tracked_from_H(pts, H)
    motion = MotionEstimator().estimate(grid, tracked, _warp_gray(gray, H))
    _assert_success(motion, grid)
    expected = _apply_H(grid.corners, H)
    assert np.allclose(motion.corners, expected, atol=0.5)
    reordered = order_corners(motion.corners)
    # order_corners re-picks index 0 as min(x+y); tracked identity must not follow it.
    assert not np.allclose(motion.corners, reordered, atol=0.5)
    for i in range(4):
        assert np.linalg.norm(motion.corners[i] - expected[i]) < 0.5
    assert np.sign(_signed_area(motion.corners)) == np.sign(_signed_area(grid.corners))
    assert np.sign(_signed_area(motion.outer_corners)) == np.sign(_signed_area(grid.outer_corners))


def test_does_not_call_order_corners(monkeypatch):
    gray, corners, outer = _textured_letter_area(seed=13)
    grid = _make_grid(gray, corners, outer)
    H = _translation_H(5.0, 3.0)
    tracked = _tracked_from_H(_lattice_points(grid, n=24, seed=13), H)

    def boom(*_args, **_kwargs):
        raise AssertionError("order_corners must not be applied to tracked corners")

    monkeypatch.setattr("ar_wordsearch.grid.frame.order_corners", boom)
    monkeypatch.setattr("ar_wordsearch.grid.detection.order_corners", boom)
    motion = MotionEstimator().estimate(grid, tracked, _warp_gray(gray, H))
    _assert_success(motion, grid)


def test_grid_structure_preserved():
    gray, corners, outer = _textured_letter_area(seed=14)
    grid = _make_grid(gray, corners, outer, rows=8, cols=8, cell_size=32)
    H = _rotation_H(float(np.mean(corners[:, 0])), float(np.mean(corners[:, 1])), 17.0)
    tracked = _tracked_from_H(_lattice_points(grid, n=40, seed=14), H)
    motion = MotionEstimator().estimate(grid, tracked, _warp_gray(gray, H))
    _assert_success(motion, grid)
    assert motion.grid.rows == 8
    assert motion.grid.cols == 8
    assert motion.grid.cell_size == 32
    assert motion.grid.neighbors is grid.neighbors
    assert motion.grid.neighbors[(0, 0)] == grid.neighbors[(0, 0)]
    assert motion.grid.confidence == grid.confidence
    assert motion.grid.coverage == grid.coverage


def test_cell_centers_and_homography_rebuilt_with_t2_convention():
    gray, corners, outer = _textured_letter_area(seed=15)
    grid = _make_grid(gray, corners, outer)
    H = _translation_H(8.0, -4.0)
    tracked = _tracked_from_H(_lattice_points(grid, n=40, seed=15), H)
    motion = MotionEstimator().estimate(grid, tracked, _warp_gray(gray, H))
    _assert_success(motion, grid)
    rebuilt = motion.grid
    cs = rebuilt.cell_size
    assert np.allclose(rebuilt.H @ rebuilt.H_inv, np.eye(3), atol=1e-6)
    dest = destination_rect(rebuilt.cols * cs, rebuilt.rows * cs)
    assert np.allclose(rebuilt.image_to_warp(rebuilt.corners), dest, atol=1e-2)
    expected_centers = _apply_H(grid.centers.reshape(-1, 2), H).reshape(grid.rows, grid.cols, 2)
    assert np.allclose(rebuilt.centers, expected_centers, atol=0.6)
    p = rebuilt.warp_to_image([[(3 + 0.5) * cs - 0.5, (2 + 0.5) * cs - 0.5]])[0]
    assert np.allclose(p, rebuilt.cell_center(2, 3), atol=1e-3)


def test_rebuild_failure_does_not_return_partial_grid():
    gray, corners, outer = _textured_letter_area(seed=16)
    grid = _make_grid(gray, corners, outer)
    H = _translation_H(4.0, 2.0)
    tracked = _tracked_from_H(_lattice_points(grid, n=24, seed=16), H)
    empty_gray = np.zeros((0, 0), np.uint8)
    motion = MotionEstimator().estimate(grid, tracked, empty_gray)
    _assert_failure(motion)
    assert np.isfinite(motion.H_delta).all()
    assert abs(float(np.linalg.det(motion.H_delta))) > 1e-8
    assert motion.grid is None

    broken = _make_grid(gray, corners, outer)
    broken.rows = 0
    motion_rows = MotionEstimator().estimate(broken, tracked, gray)
    _assert_failure(motion_rows)


def test_does_not_call_detect(monkeypatch):
    gray, corners, outer = _textured_letter_area(seed=17)
    grid = _make_grid(gray, corners, outer)
    H = _translation_H(3.0, 1.0)
    tracked = _tracked_from_H(_lattice_points(grid, n=20, seed=17), H)

    def boom(*_args, **_kwargs):
        raise AssertionError("GridDetector.detect() must not be called")

    monkeypatch.setattr(GridDetector, "detect", boom)
    motion = MotionEstimator().estimate(grid, tracked, _warp_gray(gray, H))
    _assert_success(motion, grid)


def test_rebuild_helper_still_used_for_pose(monkeypatch):
    gray, corners, outer = _textured_letter_area(seed=18)
    grid = _make_grid(gray, corners, outer)
    H = _translation_H(2.0, 2.0)
    tracked = _tracked_from_H(_lattice_points(grid, n=20, seed=18), H)
    calls = {"n": 0}
    original = rebuild_grid_from_corners

    def wrapped(*args, **kwargs):
        calls["n"] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(
        "ar_wordsearch.tracking.motion_estimator.rebuild_grid_from_corners",
        wrapped,
    )
    motion = MotionEstimator().estimate(grid, tracked, _warp_gray(gray, H))
    _assert_success(motion, grid)
    assert calls["n"] == 1


def test_config_validation():
    with pytest.raises(ValueError):
        MotionEstimatorConfig(ransac_reproj_threshold=0.0)
    with pytest.raises(ValueError):
        MotionEstimatorConfig(min_correspondences=3)
    with pytest.raises(TypeError):
        MotionEstimator(unknown_field=1)
    est = MotionEstimator(ransac_reproj_threshold=2.5)
    assert est.config.ransac_reproj_threshold == 2.5
