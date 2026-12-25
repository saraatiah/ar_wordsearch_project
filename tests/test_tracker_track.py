"""Task 7.3 Tracker TRACK pose update, on synthetic scenes with known motion."""
from __future__ import annotations

from functools import lru_cache
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from ar_wordsearch.grid.detection import GridDetector
from ar_wordsearch.preprocessing import preprocess_image
from ar_wordsearch.recognition.confidence import CellReading
from ar_wordsearch.recognition.letter_reader import LetterReader, RecognitionResult
from ar_wordsearch.tracking import Tracker, TrackingState, ValidationDecision
from ar_wordsearch.tracking.motion_estimator import rebuild_grid_from_corners
from tests.synthetic import render_scene

N = 10
W, H = 1280, 720
MAX_CORNER_ERROR_PX = 3.0
SMALL = np.zeros((8, 8), np.uint8)


@lru_cache(maxsize=1)
def _scene():
    frame, truth = render_scene(n=N, W=W, H=H, scale=0.8, seed=3)
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), truth["inner_quad"].astype(np.float32)


def _motion(dx=0.0, dy=0.0, angle=0.0, zoom=1.0, tilt=0.0):
    """Homography about the grid centre: scale/rotate, tilt, then shift."""
    cx, cy = _scene()[1].mean(axis=0)
    a = np.deg2rad(angle)
    c, s = zoom * np.cos(a), zoom * np.sin(a)
    to_origin = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]], np.float64)
    turn = np.array([[c, -s, 0], [s, c, 0], [tilt, 0, 1]], np.float64)
    back = np.array([[1, 0, cx + dx], [0, 1, cy + dy], [0, 0, 1]], np.float64)
    return back @ turn @ to_origin


def _view(h):
    gray = cv2.warpPerspective(_scene()[0], h, (W, H), borderMode=cv2.BORDER_REPLICATE)
    return gray, cv2.perspectiveTransform(_scene()[1][None], h)[0]


def _occlude(gray, quad, fraction=0.25):
    """Cover the left ``fraction`` of the letter area with a flat 'hand'."""
    out = gray.copy()
    tl, tr, br, bl = quad
    hand = np.array([tl, tl + fraction * (tr - tl), bl + fraction * (br - bl), bl])
    cv2.fillConvexPoly(out, np.round(hand).astype(np.int32), 150)
    return out


class TruthDetector:
    """Returns the exact grid of whatever view the test says is on camera."""

    def __init__(self):
        self.h = np.eye(3)
        self.n_detect = 0

    def detect(self, gray, small_gray=None):
        self.n_detect += 1
        _, quad = _view(self.h)
        seed = SimpleNamespace(
            rows=N, cols=N, cell_size=32, neighbors={}, confidence=1.0,
            coverage=1.0, corners=quad, outer_corners=quad, H=np.eye(3),
        )
        return rebuild_grid_from_corners(gray, quad, seed, quad)


class OneLetterReader:
    def __init__(self):
        self.n_read = 0

    def read_grid(self, grid, words=(), orientation=None):
        self.n_read += 1
        readings = [
            [CellReading(r, c, "A", 0.9, 0.5, [("A", 0.9)]) for c in range(N)]
            for r in range(N)
        ]
        return RecognitionResult(
            0, False, N, N, readings, np.zeros((N, N, 2), int), [], 32
        )


def _tracking(h=None):
    """A tracker that has just entered TRACK on a still paper."""
    tracker = Tracker(TruthDetector(), OneLetterReader())
    tracker._detector.h = np.eye(3) if h is None else h
    gray, _ = _view(tracker._detector.h)
    for _ in range(5):
        result = tracker.update(gray, SMALL, True)
    assert result.state is TrackingState.TRACK
    return tracker


def _error(result, quad):
    return float(np.linalg.norm(result.grid.corners - quad, axis=1).max())


def _follow(tracker, views, occlusion=0.0):
    """Track every view; return the worst corner error."""
    worst = 0.0
    for h in views:
        gray, quad = _view(h)
        if occlusion:
            gray = _occlude(gray, quad, occlusion)
        result = tracker.update(gray, SMALL, True)
        assert result.state is TrackingState.TRACK, result.reason
        assert result.validation.decision is ValidationDecision.OK
        worst = max(worst, _error(result, quad))
    return worst


# --- 7.2 anchor ---


def _read_while_moving(n_blurry):
    """Paper moves 6 px per frame from READ on; returns the first TRACK frame."""
    tracker = Tracker(TruthDetector(), OneLetterReader())
    gray, _ = _view(np.eye(3))
    for _ in range(4):
        result = tracker.update(gray, SMALL, True)
    assert result.state is TrackingState.READ

    dx = 0.0
    for _ in range(n_blurry):
        dx += 6.0
        tracker.update(_view(_motion(dx=dx))[0], SMALL, False)
    dx += 6.0
    result = tracker.update(_view(_motion(dx=dx))[0], SMALL, True)
    assert result.state is TrackingState.TRACK

    gray, quad = _view(_motion(dx=dx + 6.0))
    return tracker.update(gray, SMALL, True), quad


@pytest.mark.parametrize("n_blurry", [0, 1])
def test_paper_moving_between_lock_and_read_leaves_no_pose_offset(n_blurry):
    result, quad = _read_while_moving(n_blurry)
    assert result.state is TrackingState.TRACK, result.reason
    assert _error(result, quad) < MAX_CORNER_ERROR_PX


def test_moving_a_whole_cell_before_read_is_lost_not_wrong():
    result, _ = _read_while_moving(n_blurry=5)
    assert result.state is TrackingState.LOST


# --- wrong but self-consistent poses ---


@pytest.mark.parametrize("dx", [24, 36, 48, 60])
def test_jump_onto_neighbouring_letters_is_rejected(dx):
    tracker = _tracking()
    before = tracker._grid
    result = tracker.update(_view(_motion(dx=dx))[0], SMALL, True)
    assert result.state is TrackingState.LOST
    assert result.validation.reason.startswith("letter_mismatch")
    assert result.validation.confidence == 0.0
    assert tracker._grid is before


# --- pose accuracy ---


STEPS = np.linspace(0.0, 1.0, 31)[1:]
MOTIONS = {
    "static": [_motion()] * 10,
    "translation": [_motion(dx=150 * t, dy=-40 * t) for t in STEPS],
    "rotation": [_motion(angle=90 * t) for t in STEPS],
    "scale": [_motion(zoom=1 - 0.4 * t) for t in STEPS],
    "perspective": [_motion(tilt=6e-4 * t) for t in STEPS],
    "there_and_back": [_motion(dx=120 * np.sin(np.pi * t), angle=30 * np.sin(np.pi * t)) for t in STEPS],
}


@pytest.mark.parametrize("name", list(MOTIONS))
def test_pose_follows_motion_without_detection_and_with_few_reads(name):
    tracker = _tracking()
    n_detect, n_read = tracker._detector.n_detect, tracker._reader.n_read
    assert _follow(tracker, MOTIONS[name]) < MAX_CORNER_ERROR_PX
    assert tracker._detector.n_detect == n_detect
    # Only the reads that fill the vote window, never one per frame.
    assert tracker._reader.n_read - n_read <= 4


def test_pose_survives_quarter_occlusion_while_moving():
    views = [_motion(dx=60 * t, angle=10 * t) for t in STEPS]
    assert _follow(_tracking(), views, occlusion=0.25) < MAX_CORNER_ERROR_PX


def test_long_sequence_does_not_drift():
    """300 frames; far stricter than one frame, as chained error would add up."""
    t = np.linspace(0, 6 * np.pi, 300)
    views = [_motion(dx=80 * np.sin(a), dy=30 * np.sin(2 * a), angle=15 * np.sin(a)) for a in t]
    assert _follow(_tracking(), views) < 0.5


def test_points_are_replenished_after_occlusion_ends():
    tracker = _tracking()
    n_start = len(tracker._prev_points)
    _follow(tracker, [_motion()] * 3, occlusion=0.4)
    _follow(tracker, [_motion(dx=2.0 * i) for i in range(5)])
    assert len(tracker._prev_points) >= 0.7 * n_start


# --- anchor commit rules ---


def test_ok_moves_whole_anchor_to_current_frame():
    tracker = _tracking()
    gray, _ = _view(_motion(dx=5))
    result = tracker.update(gray, SMALL, True)
    assert _error(result, _view(_motion(dx=5))[1]) < MAX_CORNER_ERROR_PX
    assert np.array_equal(tracker._prev_gray, gray)
    assert tracker._prev_gray is not gray


def test_blurry_frames_move_the_pose_but_are_never_read():
    tracker = _tracking()
    n_read = tracker._reader.n_read
    for dx in range(8, 130, 8):
        gray, quad = _view(_motion(dx=dx))
        result = tracker.update(cv2.blur(gray, (7, 1)), SMALL, False)
        assert result.validation.decision is ValidationDecision.HOLD
        assert result.state is TrackingState.TRACK
        assert _error(result, quad) < MAX_CORNER_ERROR_PX
    assert tracker._reader.n_read == n_read
    assert _follow(tracker, [_motion(dx=136)]) < MAX_CORNER_ERROR_PX


def test_blurry_frame_on_other_letters_keeps_the_anchor():
    tracker = _tracking()
    anchor = (tracker._grid, tracker._prev_gray, tracker._prev_points)
    result = tracker.update(_view(_motion(dx=36))[0], SMALL, False)
    assert result.validation.decision is ValidationDecision.HOLD
    now = (tracker._grid, tracker._prev_gray, tracker._prev_points)
    assert all(a is b for a, b in zip(anchor, now))
    assert _follow(tracker, [_motion(dx=4)]) < MAX_CORNER_ERROR_PX


def test_fail_enters_lost_and_keeps_last_trusted_pose():
    tracker = _tracking()
    anchor = (tracker._grid, tracker._prev_gray, tracker._prev_points)
    result = tracker.update(np.full((H, W), 128, np.uint8), SMALL, True)
    assert result.validation.decision is ValidationDecision.FAIL
    assert result.state is TrackingState.LOST
    assert result.stats.n_track_fail == 1
    now = (tracker._grid, tracker._prev_gray, tracker._prev_points)
    assert all(a is b for a, b in zip(anchor, now))


def test_no_points_fails_instead_of_raising():
    tracker = _tracking()
    tracker._prev_points = np.zeros((0, 2), np.float32)
    assert tracker.update(_view(np.eye(3))[0], SMALL, True).state is TrackingState.LOST


def test_frame_size_change_fails_instead_of_raising():
    tracker = _tracking()
    result = tracker.update(np.zeros((H // 2, W // 2), np.uint8), SMALL, True)
    assert result.state is TrackingState.LOST


def test_stage_times_accumulate():
    tracker = _tracking()
    first = tracker.update(_view(np.eye(3))[0], SMALL, True).stats
    second = tracker.update(_view(np.eye(3))[0], SMALL, True).stats
    assert 0 < first.of_ms < second.of_ms
    assert 0 < first.motion_ms < second.motion_ms


# --- real T1 + T2 + T3 ---


def test_real_pipeline_reaches_track_and_follows():
    frame, truth = render_scene(n=N, W=W, H=H, scale=0.8, seed=3)
    tracker = Tracker(GridDetector(), LetterReader())
    for i in range(20):
        h = _motion(dx=4.0 * max(0, i - 5), angle=1.0 * max(0, i - 5))
        view = cv2.warpPerspective(frame, h, (W, H), borderMode=cv2.BORDER_REPLICATE)
        prepared = preprocess_image(view)
        result = tracker.update(prepared["gray_enhanced"], prepared["small_gray"], True)
        if i >= 5:
            assert result.state is TrackingState.TRACK, result.reason
            assert result.did_full_detect is False
            quad = cv2.perspectiveTransform(truth["inner_quad"][None], h)[0]
            assert _error(result, quad) < MAX_CORNER_ERROR_PX
