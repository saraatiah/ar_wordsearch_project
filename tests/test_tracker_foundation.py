"""Task 7.1 Tracker foundation: ownership, lifecycle, dispatch, result contract."""
from __future__ import annotations

import numpy as np
import pytest

from ar_wordsearch.recognition.confidence import CellReading
from ar_wordsearch.recognition.letter_reader import RecognitionResult
from ar_wordsearch.tracking import (
    Tracker,
    TrackerFrameResult,
    TrackingState,
    TrackingStateMachine,
    ValidationDecision,
    ValidationResult,
)
from ar_wordsearch.tracking.state_machine import (
    GridObservation,
    ReadOutcome,
    TransitionResult,
)

FSM_EVENTS = (
    "on_search_result",
    "on_lock_confirmation",
    "on_read_result",
    "on_track_validation",
    "on_paper_replaced",
    "on_lost_recovery",
)

HANDLERS = {
    TrackingState.SEARCH: "_step_search",
    TrackingState.LOCK: "_step_lock",
    TrackingState.READ: "_step_read",
    TrackingState.TRACK: "_step_track",
    TrackingState.LOST: "_step_lost",
}


class FakeDetector:
    def detect(self, *args, **kwargs):
        raise AssertionError("GridDetector.detect must not be called in Task 7.1")


class MissDetector:
    """SEARCH/LOCK miss: ``detect`` returns None without raising."""

    def __init__(self):
        self.n_detect = 0

    def detect(self, *args, **kwargs):
        self.n_detect += 1
        return None


class FakeReader:
    def __init__(self):
        self.n_read = 0

    def read_grid(self, *args, **kwargs):
        self.n_read += 1
        raise AssertionError("LetterReader.read_grid must not be called in Task 7.1")


def _tracker(detector=None, reader=None, words=()):
    return Tracker(detector or FakeDetector(), reader or FakeReader(), words=words)


def _gray(h=16, w=16):
    return np.zeros((h, w), np.uint8)


def _make_rec(letters, conf=0.90, rotation_deg=0, mirrored=False):
    matrix = np.array([list(row) for row in letters])
    rows, cols = matrix.shape
    readings = []
    for r in range(rows):
        row = []
        for c in range(cols):
            letter = matrix[r, c]
            row.append(
                CellReading(
                    r,
                    c,
                    letter,
                    float(conf),
                    0.50,
                    [(letter, float(conf)), ("X", 0.2), ("Z", 0.1)],
                )
            )
        readings.append(row)
    return RecognitionResult(
        rotation_deg,
        mirrored,
        rows,
        cols,
        readings,
        np.zeros((rows, cols, 2), int),
        [],
        64,
    )


def _drive_fsm(fsm: TrackingStateMachine, state: TrackingState) -> None:
    if state is TrackingState.SEARCH:
        return
    obs = GridObservation(valid=True, rows=10, cols=10)
    fsm.on_search_result(obs)
    if state is TrackingState.LOCK:
        return
    for _ in range(fsm.config.lock_confirmations):
        fsm.on_lock_confirmation(obs)
    if state is TrackingState.READ:
        return
    fsm.on_read_result(ReadOutcome(success=True))
    if state is TrackingState.TRACK:
        return
    fsm.on_track_validation(ValidationResult(decision=ValidationDecision.FAIL))
    assert fsm.state is TrackingState.LOST


def _spy_fsm_events(fsm: TrackingStateMachine):
    calls = []
    for name in FSM_EVENTS:
        def wrapped(*args, event=name, **kwargs):
            calls.append(event)
            raise AssertionError(f"FSM event {event} must not be called in Task 7.1")

        setattr(fsm, name, wrapped)
    return calls


def _record_fsm_events(fsm: TrackingStateMachine):
    calls = []
    for name in FSM_EVENTS:
        orig = getattr(fsm, name)

        def wrapped(*args, event=name, original=orig, **kwargs):
            calls.append(event)
            return original(*args, **kwargs)

        setattr(fsm, name, wrapped)
    return calls


def _spy_handlers(tracker: Tracker):
    calls = []
    for name in HANDLERS.values():
        orig = getattr(tracker, name)

        def wrapped(*args, handler=name, original=orig, **kwargs):
            calls.append(handler)
            return original(*args, **kwargs)

        setattr(tracker, name, wrapped)
    return calls


def _seed_lifecycle(tracker: Tracker) -> None:
    rec = _make_rec(["AB", "CD"])
    tracker._voter.ingest(rec, ValidationResult(decision=ValidationDecision.OK), 1)
    tracker._identity.lock(2, 2, rec.matrix, tracker._voter.orientation)
    tracker._prev_gray = np.ones((8, 8), np.uint8)
    tracker._prev_points = np.ones((3, 2), np.float32)
    tracker._grid = object()
    tracker._recognition = rec
    tracker._vote = object()
    tracker._word_results = [object()]
    assert tracker._voter.orientation is not None
    assert tracker._identity.rows == 2


def test_constructor_preserves_injected_detector_and_reader():
    detector = FakeDetector()
    reader = FakeReader()
    tracker = Tracker(detector, reader, words=["CAMERA"])
    assert tracker._detector is detector
    assert tracker._reader is reader
    assert tracker._words == ("CAMERA",)


def test_initial_state_is_search():
    tracker = _tracker(detector=MissDetector())
    assert tracker._fsm.state is TrackingState.SEARCH
    result = tracker.update(_gray(), _gray(8, 8), True)
    assert result.state is TrackingState.SEARCH


def test_initial_voter_orientation_is_none():
    tracker = _tracker()
    assert tracker._voter.orientation is None


def test_initial_paper_identity_is_empty():
    tracker = _tracker()
    assert tracker._identity.rows is None
    assert tracker._identity.cols is None
    assert tracker._identity.orientation is None


def test_statistics_start_at_zero():
    tracker = _tracker()
    stats = tracker._stats
    assert stats.n_frames == 0
    assert stats.n_eligible_stable == 0
    assert stats.n_full_detect_eligible == 0
    assert stats.n_recognitions == 0
    assert stats.n_track_fail == 0
    assert stats.n_recover == 0
    assert stats.of_ms == 0.0
    assert stats.motion_ms == 0.0
    assert stats.detect_ms == 0.0
    assert stats.read_ms == 0.0


def test_update_dispatches_lost_handler_on_miss():
    tracker = Tracker(MissDetector(), FakeReader())
    _drive_fsm(tracker._fsm, TrackingState.LOST)
    handler_calls = _spy_handlers(tracker)
    result = tracker.update(_gray(), _gray(8, 8), True)
    assert handler_calls == ["_step_lost"]
    assert result.state is TrackingState.LOST
    assert tracker._fsm.lost_frame_count == 1


def test_update_dispatches_search_handler_on_miss():
    detector = MissDetector()
    reader = FakeReader()
    tracker = _tracker(detector=detector, reader=reader)
    handler_calls = _spy_handlers(tracker)
    event_calls = _record_fsm_events(tracker._fsm)
    result = tracker.update(_gray(), _gray(8, 8), True)
    assert handler_calls == ["_step_search"]
    assert event_calls == ["on_search_result"]
    assert result.state is TrackingState.SEARCH
    assert tracker._fsm.state is TrackingState.SEARCH
    assert detector.n_detect == 1
    assert reader.n_read == 0


def test_update_dispatches_lock_handler_on_miss():
    detector = MissDetector()
    reader = FakeReader()
    tracker = _tracker(detector=detector, reader=reader)
    _drive_fsm(tracker._fsm, TrackingState.LOCK)
    assert tracker._grid is None
    handler_calls = _spy_handlers(tracker)
    event_calls = _record_fsm_events(tracker._fsm)
    result = tracker.update(_gray(), _gray(8, 8), True)
    assert handler_calls == ["_step_lock"]
    assert event_calls == ["on_lock_confirmation"]
    assert result.state is TrackingState.LOCK
    assert tracker._fsm.state is TrackingState.LOCK
    assert detector.n_detect == 1
    assert reader.n_read == 0


def test_update_dispatches_read_handler_on_missing_grid():
    detector = FakeDetector()
    reader = FakeReader()
    tracker = _tracker(detector=detector, reader=reader)
    _drive_fsm(tracker._fsm, TrackingState.READ)
    assert tracker._grid is None
    handler_calls = _spy_handlers(tracker)
    event_calls = _record_fsm_events(tracker._fsm)
    result = tracker.update(_gray(), _gray(8, 8), True)
    assert handler_calls == ["_step_read"]
    assert event_calls == ["on_read_result"]
    assert result.state is TrackingState.READ
    assert tracker._fsm.state is TrackingState.READ
    assert reader.n_read == 0


@pytest.mark.parametrize("gray", [None, np.array([]), np.zeros((0, 0), np.uint8)])
def test_invalid_or_empty_gray_produces_no_fsm_event(gray):
    tracker = _tracker()
    handler_calls = _spy_handlers(tracker)
    event_calls = _spy_fsm_events(tracker._fsm)
    result = tracker.update(gray, _gray(8, 8), True)
    assert event_calls == []
    assert handler_calls == []
    assert result.grid is None
    assert result.state is TrackingState.SEARCH
    assert isinstance(result, TrackerFrameResult)


def test_internal_frame_ids_are_unique_and_monotonic():
    tracker = _tracker(detector=MissDetector())
    gray = _gray()
    small = _gray(8, 8)
    tracker.update(gray, small, True)
    first = tracker._last_frame_id
    tracker.update(gray, small, True)
    second = tracker._last_frame_id
    tracker.update(gray, small, True)
    third = tracker._last_frame_id
    assert first != second != third
    assert first < second < third
    assert tracker._stats.n_frames == 3


def test_explicit_frame_ids_are_accepted():
    tracker = _tracker(detector=MissDetector())
    result = tracker.update(_gray(), _gray(8, 8), True, frame_id=7)
    assert tracker._last_frame_id == 7
    assert result.state is TrackingState.SEARCH
    tracker.update(_gray(), _gray(8, 8), True, frame_id="frame-a")
    assert tracker._last_frame_id == "frame-a"


def test_reset_is_idempotent():
    tracker = _tracker(detector=MissDetector())
    tracker.update(_gray(), _gray(8, 8), True)
    assert tracker._stats.n_frames == 1
    tracker.reset()
    assert tracker._fsm.state is TrackingState.SEARCH
    assert tracker._stats.n_frames == 0
    tracker.reset()
    assert tracker._fsm.state is TrackingState.SEARCH
    assert tracker._stats.n_frames == 0
    assert tracker._voter.orientation is None
    assert tracker._identity.rows is None


def test_reset_clears_voter_and_identity():
    tracker = _tracker()
    _seed_lifecycle(tracker)
    tracker.reset()
    assert tracker._voter.orientation is None
    assert tracker._identity.rows is None
    assert tracker._identity.cols is None
    assert tracker._identity.orientation is None
    assert tracker._prev_gray is None
    assert tracker._prev_points is None
    assert tracker._grid is None
    assert tracker._recognition is None
    assert tracker._vote is None
    assert tracker._word_results is None


def test_reset_returns_fsm_to_search():
    tracker = _tracker()
    _drive_fsm(tracker._fsm, TrackingState.TRACK)
    assert tracker._fsm.state is TrackingState.TRACK
    tracker.reset()
    assert tracker._fsm.state is TrackingState.SEARCH
    tracker.reset()
    assert tracker._fsm.state is TrackingState.SEARCH


def test_accepted_search_entry_clears_lifecycle_state():
    tracker = _tracker()
    _seed_lifecycle(tracker)
    tr = TransitionResult(
        previous_state=TrackingState.LOCK,
        state=TrackingState.SEARCH,
        accepted=True,
        reason="lock miss limit reached; returning to SEARCH",
    )
    tracker._maybe_clear_on_search(tr)
    assert tracker._voter.orientation is None
    assert tracker._identity.rows is None
    assert tracker._prev_gray is None
    assert tracker._prev_points is None
    assert tracker._grid is None
    assert tracker._recognition is None
    assert tracker._vote is None
    assert tracker._word_results is None
    assert tracker._stats.n_frames == 0


def test_rejected_or_search_to_search_does_not_clear_lifecycle_state():
    tracker = _tracker()
    _seed_lifecycle(tracker)
    rejected = TransitionResult(
        previous_state=TrackingState.LOCK,
        state=TrackingState.SEARCH,
        accepted=False,
        reason="rejected",
    )
    tracker._maybe_clear_on_search(rejected)
    assert tracker._voter.orientation is not None
    assert tracker._identity.rows == 2
    assert tracker._prev_gray is not None
    assert tracker._grid is not None

    stay = TransitionResult(
        previous_state=TrackingState.SEARCH,
        state=TrackingState.SEARCH,
        accepted=True,
        reason="no valid grid; remaining in SEARCH",
    )
    tracker._maybe_clear_on_search(stay)
    assert tracker._voter.orientation is not None
    assert tracker._identity.rows == 2
    assert tracker._prev_gray is not None
    assert tracker._grid is not None
    assert tracker._recognition is not None


def test_returned_stats_are_independent_copies():
    tracker = _tracker(detector=MissDetector())
    result = tracker.update(_gray(), _gray(8, 8), True)
    assert result.stats.n_frames == 1
    assert result.stats is not tracker._stats
    result.stats.n_frames = 99
    assert tracker._stats.n_frames == 1
    later = tracker.update(_gray(), _gray(8, 8), True)
    assert later.stats.n_frames == 2
    assert tracker._stats.n_frames == 2


def test_public_exports_work():
    from ar_wordsearch.tracking import Tracker as ExportedTracker
    from ar_wordsearch.tracking import TrackerFrameResult as ExportedResult

    assert ExportedTracker is Tracker
    assert ExportedResult is TrackerFrameResult
    tracker = ExportedTracker(MissDetector(), FakeReader())
    result = tracker.update(_gray(), _gray(8, 8), True)
    assert isinstance(result, ExportedResult)


@pytest.mark.parametrize("state", list(TrackingState))
def test_force_read_restarts_at_lock_only_from_track(state):
    tracker = Tracker(FakeDetector(), FakeReader())
    _drive_fsm(tracker._fsm, state)
    grid = tracker._grid = object()
    if state is TrackingState.TRACK:
        assert tracker.force_read() is True
        assert tracker._fsm.state is TrackingState.LOCK
        assert tracker._grid is None
    else:
        assert tracker.force_read() is False
        assert tracker._fsm.state is state
        assert tracker._grid is grid
