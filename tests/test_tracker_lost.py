"""Task 7.5: leaving LOST for TRACK, LOCK, or SEARCH."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from ar_wordsearch.tracking import IdentityLabel, Tracker, TrackingState
from ar_wordsearch.tracking import tracker as tracker_module
from tests.test_tracker_track import (
    MAX_CORNER_ERROR_PX, SMALL, H, TruthDetector, W, _error, _motion, _view,
)
from tests.test_tracker_track_voting import (
    FLAT, GRAY, OTHER, PAPER, WORDS, Reader, _real_tracking, _real_update, _rec,
    _scene, _two_papers, _under_hand,
)

TIMEOUT = 15


class Detector(TruthDetector):
    """Sees no grid while the paper is hidden."""

    visible = True

    def detect(self, gray, small_gray=None):
        grid = super().detect(gray, small_gray)
        return grid if self.visible else None


def _lost():
    """A tracker that voted a few times and then had its paper covered."""
    tracker = Tracker(Detector(), Reader(), WORDS)
    for _ in range(20):
        tracker.update(GRAY, SMALL, True)
    tracker._detector.visible = False
    assert tracker.update(FLAT, SMALL, True).state is TrackingState.LOST
    return tracker


def _show(tracker, h, rec=None):
    tracker._detector.visible = True
    tracker._detector.h = h
    if rec is not None:
        tracker._reader.rec = rec
    return tracker.update(_view(h)[0], SMALL, True)


MOVED = _motion(dx=150, dy=-30)


# --- same paper ---


def test_uncovered_paper_resumes_without_detection():
    tracker = _lost()
    words = tracker._word_results
    result = tracker.update(GRAY, SMALL, True)
    assert result.state is TrackingState.TRACK
    assert result.did_full_detect is False
    assert result.did_recognition is False
    assert result.stats.n_recover == 1
    assert tracker._word_results is words
    # Flow cannot read, so the paper is checked on the very next frame.
    checked = tracker.update(GRAY, SMALL, True)
    assert checked.did_recognition is True
    assert checked.identity.label is IdentityLabel.SAME


def test_moved_paper_is_redetected_and_keeps_votes_and_words(monkeypatch):
    tracker = _lost()
    monkeypatch.setattr(tracker_module, "search_words", None)  # must not run
    votes = tracker._voter.snapshot().n_frames
    detect_ms = tracker._stats.detect_ms
    result = _show(tracker, MOVED)
    assert result.state is TrackingState.TRACK
    assert result.detect_kind == "lost"
    assert result.stats.n_recover == 1
    assert result.stats.detect_ms > detect_ms
    assert result.vote.n_frames == votes + 1
    assert [w.status for w in result.words] == ["found", "found"]
    assert _error(result, _view(MOVED)[1]) < MAX_CORNER_ERROR_PX

    after = _motion(dx=155, dy=-30)
    result = tracker.update(_view(after)[0], SMALL, True)
    assert result.state is TrackingState.TRACK
    assert _error(result, _view(after)[1]) < MAX_CORNER_ERROR_PX


# --- different paper ---


def test_different_paper_needs_two_reads_then_restarts():
    tracker = _lost()
    first = _show(tracker, MOVED, _rec(OTHER))
    assert first.state is TrackingState.LOST
    assert first.identity.label is IdentityLabel.DIFFERENT
    second = _show(tracker, MOVED)
    assert second.state is TrackingState.LOCK
    assert second.did_full_detect is True
    assert second.did_recognition is True
    assert (second.recognition, second.words, second.vote) == (None,) * 3
    for _ in range(4):
        result = _show(tracker, MOVED)
    assert result.state is TrackingState.TRACK
    assert np.array_equal(result.recognition.matrix, OTHER)
    assert result.stats.n_recover == 0


def test_one_wrong_detection_does_not_drop_the_paper():
    tracker = _lost()
    _show(tracker, MOVED, _rec(OTHER))
    tracker._detector.visible = False
    tracker.update(FLAT, SMALL, True)
    assert _show(tracker, MOVED, _rec(OTHER)).state is TrackingState.LOST
    assert _show(tracker, MOVED, _rec(PAPER)).state is TrackingState.TRACK


# --- no decision ---


@pytest.mark.parametrize("rec", [_under_hand(), cv2.error("x")])
def test_unclear_read_stays_lost_and_keeps_everything(rec):
    tracker = _lost()
    before = (tracker._grid, tracker._recognition, tracker._word_results)
    assert _show(tracker, MOVED, rec).state is TrackingState.LOST
    now = (tracker._grid, tracker._recognition, tracker._word_results)
    assert all(a is b for a, b in zip(before, now))


@pytest.mark.parametrize("is_good", [True, False])
def test_timeout_returns_to_search_with_nothing_left(is_good):
    tracker = _lost()
    n_detect = tracker._detector.n_detect
    for _ in range(TIMEOUT - 1):
        assert tracker.update(FLAT, SMALL, is_good).state is TrackingState.LOST
    result = tracker.update(FLAT, SMALL, is_good)
    assert result.state is TrackingState.SEARCH
    assert result.did_full_detect is is_good
    assert tracker._detector.n_detect - n_detect == (TIMEOUT if is_good else 0)
    assert (result.grid, result.recognition, result.words, result.vote) == (None,) * 4
    for _ in range(5):
        result = _show(tracker, np.eye(3))
    assert result.state is TrackingState.TRACK


# --- real T1 + T2 + T3 ---


@pytest.mark.parametrize("angle, tilt", [(20, 0.0), (90, 0.0), (180, 0.0), (0, 4e-4)])
def test_real_paper_returns_turned_or_tilted(angle, tilt):
    frame, _ = _scene(3)
    tracker = _real_tracking(frame)
    letters = tracker._recognition.matrix
    votes = tracker._voter.snapshot().n_frames
    before = tracker._recognition.upright_centers(tracker._grid)
    for _ in range(3):
        result = _real_update(tracker, np.full_like(frame, 128))
    assert result.state is TrackingState.LOST

    # Shrunk so that no corner of the turned paper leaves the picture.
    zoom = 0.75 if angle in (20, 90) else 1.0
    h = _motion(angle=angle, tilt=tilt, zoom=zoom)
    view = cv2.warpPerspective(frame, h, (W, H), borderMode=cv2.BORDER_REPLICATE)
    result = _real_update(tracker, view)
    assert result.state is TrackingState.TRACK, result.reason
    assert np.array_equal(result.recognition.matrix, letters)
    assert result.vote.n_frames >= votes
    # Every letter must be drawn where it is now, not where the corner order
    # of the first detection would put it.
    truth = cv2.perspectiveTransform(before.reshape(1, -1, 2).astype(np.float32), h)
    now = result.recognition.upright_centers(result.grid).reshape(-1, 2)
    assert np.linalg.norm(now - truth[0], axis=1).max() < MAX_CORNER_ERROR_PX
    for _ in range(4):
        result = _real_update(tracker, view)
        assert result.state is TrackingState.TRACK, result.reason
    assert np.array_equal(result.recognition.matrix, letters)


def test_real_paper_swapped_between_two_frames_is_read_fresh():
    frame, other, _ = _two_papers()
    expected = _real_tracking(other)._recognition.matrix
    tracker = _real_tracking(frame)
    states = []
    for _ in range(12):
        result = _real_update(tracker, other)
        states.append(result.state)
    assert states[0] is TrackingState.LOST
    assert TrackingState.SEARCH not in states
    assert result.state is TrackingState.TRACK
    assert np.array_equal(result.recognition.matrix, expected)
