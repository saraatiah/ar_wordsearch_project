"""Task 2 optical flow: feature selection, LK tracking, invalid-point rejection."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from ar_wordsearch.grid.cell_map import build_neighbor_map
from ar_wordsearch.grid.detection import GridResult
from ar_wordsearch.grid.perspective import invert_homography, warp_quad
from ar_wordsearch.preprocessing import preprocess_image
from ar_wordsearch.tracking import OpticalFlow, OpticalFlowConfig, TrackedPoints


def _textured_letter_area(h=240, w=320, seed=0):
    """Gray image with letters inside a quad and strong corners outside it."""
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
    # High-contrast checkers in the margin (must not be selected).
    for y in range(4, h - 4, 12):
        for x in (8, 12, w - 16, w - 12):
            cv2.rectangle(img, (x, y), (x + 6, y + 6), 0, -1)
            cv2.rectangle(img, (x + 2, y + 2), (x + 4, y + 4), 255, -1)
    for x in range(4, w - 4, 12):
        for y in (6, 10, h - 14, h - 10):
            cv2.rectangle(img, (x, y), (x + 6, y + 6), 0, -1)
    corners = np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    outer = np.float32([[10, 8], [w - 10, 8], [w - 10, h - 8], [10, h - 8]])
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


def _inside_hull(points: np.ndarray, corners: np.ndarray, dilate_px: int = 3) -> np.ndarray:
    hull = cv2.convexHull(np.asarray(corners, np.float32).reshape(-1, 1, 2)).astype(np.int32)
    h = int(np.ceil(points[:, 1].max(initial=0) + dilate_px + 4))
    w = int(np.ceil(points[:, 0].max(initial=0) + dilate_px + 4))
    h = max(h, int(np.ceil(corners[:, 1].max() + dilate_px + 4)))
    w = max(w, int(np.ceil(corners[:, 0].max() + dilate_px + 4)))
    mask = np.zeros((h + 8, w + 8), np.uint8)
    cv2.fillConvexPoly(mask, hull, 255)
    if dilate_px > 0:
        k = 2 * dilate_px + 1
        mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    inside = []
    for x, y in points:
        ix, iy = int(round(x)), int(round(y))
        if iy < 0 or ix < 0 or iy >= mask.shape[0] or ix >= mask.shape[1]:
            inside.append(False)
        else:
            inside.append(bool(mask[iy, ix]))
    return np.asarray(inside, dtype=bool)


def _assert_tracked_contract(tracked: TrackedPoints) -> None:
    assert isinstance(tracked, TrackedPoints)
    assert tracked.prev.dtype == np.float32 and tracked.prev.ndim == 2
    assert tracked.curr.dtype == np.float32 and tracked.curr.ndim == 2
    assert tracked.prev.shape[1] == 2 and tracked.curr.shape[1] == 2
    n = tracked.prev.shape[0]
    assert tracked.curr.shape[0] == n
    assert tracked.status.shape == (n,) and tracked.status.dtype == np.uint8
    assert tracked.err.shape == (n,) and tracked.err.dtype == np.float32
    assert tracked.fb_err.shape == (n,) and tracked.fb_err.dtype == np.float32
    assert tracked.inlier_mask.shape == (n,) and tracked.inlier_mask.dtype == bool
    if n:
        assert np.all(tracked.status == 1)
        assert not np.any(tracked.inlier_mask)
        assert np.isfinite(tracked.prev).all()
        assert np.isfinite(tracked.curr).all()


def test_select_features_inside_letter_area():
    gray, corners, outer = _textured_letter_area()
    grid = _make_grid(gray, corners, outer)
    of = OpticalFlow()
    points = of.select_features(gray, grid=grid)
    assert points.shape[1] == 2 and points.dtype == np.float32
    assert 4 <= points.shape[0] <= of.config.max_points
    assert _inside_hull(points, grid.corners, of.config.mask_dilate_px).all()
    for corner in grid.corners:
        assert np.min(np.linalg.norm(points - corner, axis=1)) < 1.5


def test_select_features_excludes_outside_mask():
    gray, corners, outer = _textured_letter_area()
    grid = _make_grid(gray, corners, outer)
    of = OpticalFlow()
    points = of.select_features(gray, grid=grid)
    assert points.shape[0] > 0
    # Margin checkers sit outside the letter-area hull (and outside outer band).
    xs, ys = points[:, 0], points[:, 1]
    assert not np.any(xs < 20) and not np.any(xs > gray.shape[1] - 20)
    assert not np.any(ys < 16) and not np.any(ys > gray.shape[0] - 16)
    frame_band = ~_inside_hull(points, grid.corners, of.config.mask_dilate_px)
    assert not np.any(frame_band)


def test_select_features_uses_corners_not_outer_corners():
    gray, corners, outer = _textured_letter_area()
    grid = _make_grid(gray, corners, outer)
    of = OpticalFlow(include_lattice=False, max_points=80)
    points = of.select_features(gray, grid=grid)
    assert _inside_hull(points, grid.corners, of.config.mask_dilate_px).all()
    # A point near an outer-corner, far from the letter area, must not appear.
    for oc in grid.outer_corners:
        dist_inner = np.linalg.norm(grid.corners - oc, axis=1).min()
        if dist_inner < 25:
            continue
        assert np.min(np.linalg.norm(points - oc, axis=1)) > 8.0


def test_select_features_mask_only_respects_mask():
    gray, corners, _outer = _textured_letter_area()
    of = OpticalFlow()
    mask = of.letter_area_mask(gray.shape, corners)
    points = of.select_features(gray, mask=mask)
    assert points.shape[0] > 0
    assert _inside_hull(points, corners, of.config.mask_dilate_px).all()


def test_select_features_without_region_is_empty():
    gray, _corners, _outer = _textured_letter_area()
    points = OpticalFlow().select_features(gray)
    assert points.shape == (0, 2)
    assert points.dtype == np.float32


def test_select_features_uniform_image_without_grid():
    gray = np.full((120, 160), 128, np.uint8)
    mask = np.zeros((120, 160), np.uint8)
    mask[20:100, 20:140] = 255
    points = OpticalFlow().select_features(gray, mask=mask)
    assert points.shape == (0, 2)


def test_track_identical_frames_near_zero_flow():
    gray, corners, outer = _textured_letter_area(seed=1)
    grid = _make_grid(gray, corners, outer)
    of = OpticalFlow()
    prev = of.select_features(gray, grid=grid)
    assert prev.shape[0] >= 8
    tracked = of.track(gray, gray.copy(), prev)
    _assert_tracked_contract(tracked)
    assert tracked.prev.shape[0] >= 8
    flow = tracked.curr - tracked.prev
    assert float(np.median(np.linalg.norm(flow, axis=1))) < 0.5


def test_track_known_translation():
    gray, corners, outer = _textured_letter_area(seed=2)
    grid = _make_grid(gray, corners, outer)
    of = OpticalFlow()
    prev = of.select_features(gray, grid=grid)
    assert prev.shape[0] >= 10
    dx, dy = 6.0, -4.0
    matrix = np.float32([[1, 0, dx], [0, 1, dy]])
    shifted = cv2.warpAffine(
        gray,
        matrix,
        (gray.shape[1], gray.shape[0]),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=210,
    )
    tracked = of.track(gray, shifted, prev)
    _assert_tracked_contract(tracked)
    n_in = prev.shape[0]
    n_ok = tracked.prev.shape[0]
    assert n_ok / n_in >= 0.70
    disp = tracked.curr - tracked.prev
    err = np.linalg.norm(disp - np.float32([dx, dy]), axis=1)
    assert float(np.mean(err < 2.0)) >= 0.70
    assert abs(float(np.median(disp[:, 0])) - dx) < 0.75
    assert abs(float(np.median(disp[:, 1])) - dy) < 0.75


def test_track_rejects_unsuccessful_and_scrambled_next_frame():
    gray, corners, outer = _textured_letter_area(seed=3)
    grid = _make_grid(gray, corners, outer)
    of = OpticalFlow()
    prev = of.select_features(gray, grid=grid)
    scrambled = np.random.default_rng(9).integers(0, 256, gray.shape, dtype=np.uint8)
    tracked = of.track(gray, scrambled, prev)
    _assert_tracked_contract(tracked)
    assert tracked.prev.shape[0] <= max(1, int(0.15 * prev.shape[0]))


def test_track_rejects_nonfinite_and_out_of_bounds():
    gray, corners, outer = _textured_letter_area(seed=4)
    grid = _make_grid(gray, corners, outer)
    of = OpticalFlow()
    good = of.select_features(gray, grid=grid)[:12]
    assert good.shape[0] >= 4
    bad = np.float32([
        [np.nan, 10],
        [20, np.inf],
        [-8, 40],
        [gray.shape[1] + 5, 30],
        [40, gray.shape[0] + 9],
    ])
    tracked = of.track(gray, gray, np.vstack([good, bad]))
    _assert_tracked_contract(tracked)
    assert tracked.prev.shape[0] <= good.shape[0]
    assert tracked.prev.shape[0] >= 1
    assert np.isfinite(tracked.prev).all() and np.isfinite(tracked.curr).all()
    h, w = gray.shape
    assert np.all((tracked.curr[:, 0] >= 0) & (tracked.curr[:, 0] < w))
    assert np.all((tracked.curr[:, 1] >= 0) & (tracked.curr[:, 1] < h))
    for p in bad:
        if not np.isfinite(p).all():
            continue
        if tracked.prev.shape[0] == 0:
            break
        assert np.min(np.linalg.norm(tracked.prev - p, axis=1)) > 1e-3


def test_track_empty_and_insufficient_points():
    gray, _corners, _outer = _textured_letter_area()
    of = OpticalFlow()
    empty = of.track(gray, gray, np.zeros((0, 2), np.float32))
    _assert_tracked_contract(empty)
    assert empty.prev.shape == (0, 2)
    single = np.float32([[-1, -1]])
    none = of.track(gray, gray, single)
    _assert_tracked_contract(none)
    assert none.prev.shape == (0, 2)


def test_track_mismatched_and_invalid_frames():
    gray, corners, outer = _textured_letter_area()
    grid = _make_grid(gray, corners, outer)
    of = OpticalFlow()
    points = of.select_features(gray, grid=grid)
    mismatched = of.track(gray, gray[:80], points)
    _assert_tracked_contract(mismatched)
    assert mismatched.prev.shape == (0, 2)
    assert of.track(None, gray, points).prev.shape == (0, 2)
    assert of.track(gray, np.zeros((0, 0), np.uint8), points).prev.shape == (0, 2)


def test_tracked_points_types_and_inlier_mask_unset():
    gray, corners, outer = _textured_letter_area(seed=5)
    grid = _make_grid(gray, corners, outer)
    of = OpticalFlow()
    prev = of.select_features(gray, grid=grid)
    tracked = of.track(gray, gray, prev)
    _assert_tracked_contract(tracked)
    assert tracked.prev.shape[0] > 0
    assert tracked.inlier_mask.tolist() == [False] * tracked.prev.shape[0]


def test_coordinates_match_full_resolution_gray_enhanced():
    gray, corners, outer = _textured_letter_area(h=360, w=480, seed=7)
    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    prepared = preprocess_image(bgr)
    enhanced = prepared["gray_enhanced"]
    small = prepared["small_gray"]
    assert enhanced.shape == gray.shape
    assert small.shape[0] < enhanced.shape[0]
    grid = _make_grid(enhanced, corners, outer)
    of = OpticalFlow()
    points = of.select_features(enhanced, grid=grid)
    assert points.shape[0] > 0
    assert np.all((points[:, 0] >= 0) & (points[:, 0] < enhanced.shape[1]))
    assert np.all((points[:, 1] >= 0) & (points[:, 1] < enhanced.shape[0]))
    # Letter-area x extends past the downscaled detection width; full-res coords
    # must not be silently expressed in small_gray pixels.
    assert float(points[:, 0].max()) > small.shape[1]
    assert np.min(np.linalg.norm(points - grid.corners[0], axis=1)) < 2.0
    tracked = of.track(enhanced, enhanced, points)
    _assert_tracked_contract(tracked)
    if tracked.prev.shape[0]:
        assert tracked.curr[:, 0].max() < enhanced.shape[1]
        assert tracked.curr[:, 1].max() < enhanced.shape[0]


def test_color_frame_is_converted_like_other_tracking_helpers():
    gray, corners, outer = _textured_letter_area(seed=6)
    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    grid = _make_grid(gray, corners, outer)
    of = OpticalFlow()
    points = of.select_features(bgr, grid=grid)
    tracked = of.track(bgr, bgr, points)
    _assert_tracked_contract(tracked)
    assert points.shape[0] > 0


def test_config_validation():
    with pytest.raises(ValueError):
        OpticalFlowConfig(max_points=0)
    with pytest.raises(ValueError):
        OpticalFlowConfig(fb_threshold_px=-0.1)
    with pytest.raises(ValueError):
        OpticalFlowConfig(lk_win_size=(20, 21))
    with pytest.raises(TypeError):
        OpticalFlow(unknown_field=1)


def test_forward_backward_threshold_is_applied():
    gray, corners, outer = _textured_letter_area(seed=8)
    grid = _make_grid(gray, corners, outer)
    prev = OpticalFlow().select_features(gray, grid=grid)
    strict = OpticalFlow(fb_threshold_px=0.0)
    tracked = strict.track(gray, gray, prev)
    _assert_tracked_contract(tracked)
    if tracked.fb_err.size:
        assert float(tracked.fb_err.max()) <= 0.0 + 1e-6
