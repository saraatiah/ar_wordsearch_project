"""Task 7.2 Tracker SEARCH / LOCK / READ handlers."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from ar_wordsearch.grid.cell_map import build_neighbor_map
from ar_wordsearch.grid.detection import GridResult
from ar_wordsearch.recognition.confidence import CellReading
from ar_wordsearch.recognition.letter_reader import RecognitionResult
from ar_wordsearch.tracking import (
    Tracker,
    TrackingState,
    TrackingStateMachineConfig,
    ValidationDecision,
)
from ar_wordsearch.tracking.paper_swap import (
    IdentityLabel,
    IdentityObservation,
)
from ar_wordsearch.tracking.state_machine import GridObservation

HANDLERS = {
    TrackingState.SEARCH: "_step_search",
    TrackingState.LOCK: "_step_lock",
    TrackingState.READ: "_step_read",
    TrackingState.TRACK: "_step_track",
    TrackingState.LOST: "_step_lost",
}

FSM_EVENTS = (
    "on_search_result",
    "on_lock_confirmation",
    "on_read_result",
    "on_track_validation",
    "on_paper_replaced",
    "on_lost_recovery",
)


class QueueDetector:
    def __init__(self, items=()):
        self.items = list(items)
        self.n_detect = 0

    def detect(self, gray, small_gray=None):
        self.n_detect += 1
        if not self.items:
            return None
        item = self.items.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


class RepeatDetector:
    def __init__(self, grid):
        self.grid = grid
        self.n_detect = 0

    def detect(self, gray, small_gray=None):
        self.n_detect += 1
        return self.grid


class QueueReader:
    def __init__(self, items=()):
        self.items = list(items)
        self.n_read = 0
        self.calls = []

    def read_grid(self, grid, words=(), orientation=None):
        self.n_read += 1
        self.calls.append((grid, tuple(words), orientation))
        if not self.items:
            raise AssertionError("unexpected read_grid call")
        item = self.items.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


class RaisingReader:
    def __init__(self):
        self.n_read = 0

    def read_grid(self, *args, **kwargs):
        self.n_read += 1
        raise AssertionError("LetterReader.read_grid must not be called")


def _gray(h=240, w=240):
    return np.zeros((h, w), np.uint8)


def _stub_grid(rows=10, cols=10, cell_size=8, corners=None, shift=0.0):
    if corners is None:
        corners = np.float32([[20, 20], [220, 20], [220, 220], [20, 220]])
    corners = np.asarray(corners, np.float32).reshape(4, 2) + np.float32([shift, 0])
    identity = np.eye(3, dtype=np.float64)
    return GridResult(
        rows=rows,
        cols=cols,
        corners=corners.copy(),
        outer_corners=corners + np.float32([[-8, -8], [8, -8], [8, 8], [-8, 8]]),
        H=identity,
        H_inv=identity.copy(),
        cell_size=cell_size,
        warped=np.zeros((rows * cell_size, cols * cell_size), np.uint8),
        centers=np.zeros((rows, cols, 2), np.float32),
        neighbors=build_neighbor_map(rows, cols),
        confidence=0.5,
        coverage=0.9,
    )


def _make_rec(letters, conf=0.90, rotation_deg=0, mirrored=False, blanks=None):
    blanks = blanks or set()
    matrix = np.array([list(row) for row in letters])
    rows, cols = matrix.shape
    readings = []
    for r in range(rows):
        row = []
        for c in range(cols):
            letter = matrix[r, c]
            if (r, c) in blanks:
                row.append(CellReading(r, c, "?", 0.0, 0.0, [], blank=True))
            else:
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


class _BadShapeRec(RecognitionResult):
    @property
    def matrix(self):
        return np.zeros((1, 1), dtype="<U1")


class _MismatchRec(RecognitionResult):
    @property
    def matrix(self):
        arr = np.array([[c.letter for c in row] for row in self.readings])
        arr = arr.copy()
        arr[0, 0] = "Z" if arr[0, 0] != "Z" else "Y"
        return arr


def _spy_handlers(tracker: Tracker):
    calls = []
    for name in HANDLERS.values():
        orig = getattr(tracker, name)

        def wrapped(*args, handler=name, original=orig, **kwargs):
            calls.append(handler)
            return original(*args, **kwargs)

        setattr(tracker, name, wrapped)
    return calls


def _record_fsm_events(fsm):
    calls = []
    observations = []
    for name in FSM_EVENTS:
        orig = getattr(fsm, name)

        def wrapped(*args, event=name, original=orig, **kwargs):
            calls.append(event)
            if args:
                observations.append(args[0])
            return original(*args, **kwargs)

        setattr(fsm, name, wrapped)
    return calls, observations


def _forbid_track(of):
    def boom(*args, **kwargs):
        raise AssertionError("OpticalFlow.track must not be called")

    of.track = boom


def _cv2_error(message="feature selection failed"):
    try:
        return cv2.error(message)
    except TypeError:
        return cv2.error()


def _identity_letters():
    return ["ABCD", "EFGH", "IJKL"]


# --- SEARCH ---


def test_search_blur_does_not_detect_or_emit_fsm_event():
    detector = QueueDetector([_stub_grid()])
    reader = RaisingReader()
    tracker = Tracker(detector, reader)
    events, _obs = _record_fsm_events(tracker._fsm)
    result = tracker.update(_gray(), _gray(8, 8), False)
    assert detector.n_detect == 0
    assert reader.n_read == 0
    assert events == []
    assert result.state is TrackingState.SEARCH
    assert result.did_full_detect is False
    assert result.detect_kind == "none"


def test_search_missing_detection_emits_invalid_search_and_stays_search():
    detector = QueueDetector([None])
    tracker = Tracker(detector, RaisingReader())
    events, obs = _record_fsm_events(tracker._fsm)
    result = tracker.update(_gray(), _gray(8, 8), True)
    assert detector.n_detect == 1
    assert events == ["on_search_result"]
    assert isinstance(obs[0], GridObservation)
    assert obs[0].valid is False
    assert result.state is TrackingState.SEARCH
    assert result.did_full_detect is True
    assert result.detect_kind == "search"
    assert result.grid is None


def test_search_valid_grid_stores_grid_and_enters_lock():
    grid = _stub_grid(rows=8, cols=12)
    detector = QueueDetector([grid])
    tracker = Tracker(detector, RaisingReader())
    handlers = _spy_handlers(tracker)
    events, obs = _record_fsm_events(tracker._fsm)
    _forbid_track(tracker._optical_flow)
    orig_select = tracker._optical_flow.select_features

    def no_select(*args, **kwargs):
        raise AssertionError("select_features must not be called in SEARCH")

    tracker._optical_flow.select_features = no_select
    result = tracker.update(_gray(), _gray(8, 8), True)
    tracker._optical_flow.select_features = orig_select
    assert handlers == ["_step_search"]
    assert events == ["on_search_result"]
    assert obs[0].valid is True
    assert obs[0].rows == 8
    assert obs[0].cols == 12
    assert obs[0].corner_motion_px is None
    assert result.state is TrackingState.LOCK
    assert tracker._fsm.confirmation_count == 0
    assert tracker._grid is grid
    assert tracker._lock_corners is None
    assert tracker._identity.rows is None
    assert tracker._voter.orientation is None
    assert tracker._prev_points is None
    assert result.did_full_detect is True
    assert result.detect_kind == "search"
    assert tracker._stats.n_eligible_stable == 0
    assert tracker._stats.n_full_detect_eligible == 0


def test_search_to_lock_does_not_run_lock_handler_same_frame():
    detector = QueueDetector([_stub_grid()])
    tracker = Tracker(detector, RaisingReader())
    handlers = _spy_handlers(tracker)
    tracker.update(_gray(), _gray(8, 8), True)
    assert handlers == ["_step_search"]
    assert tracker._fsm.state is TrackingState.LOCK


# --- LOCK ---


def test_first_lock_confirmation_has_no_corner_motion():
    grid = _stub_grid()
    detector = QueueDetector([grid, grid])
    tracker = Tracker(
        detector,
        RaisingReader(),
        fsm_config=TrackingStateMachineConfig(lock_confirmations=3),
    )
    tracker.update(_gray(), _gray(8, 8), True)
    assert tracker._fsm.state is TrackingState.LOCK
    events, obs = _record_fsm_events(tracker._fsm)
    result = tracker.update(_gray(), _gray(8, 8), True)
    assert events == ["on_lock_confirmation"]
    assert obs[0].valid is True
    assert obs[0].corner_motion_px is None
    assert result.state is TrackingState.LOCK
    assert tracker._fsm.confirmation_count == 1
    assert tracker._lock_corners is not None
    np.testing.assert_allclose(tracker._lock_corners, grid.corners)


def test_three_consecutive_low_motion_confirmations_enter_read():
    grid = _stub_grid()
    detector = RepeatDetector(grid)
    reader = RaisingReader()
    tracker = Tracker(detector, reader)
    _forbid_track(tracker._optical_flow)
    orig_select = tracker._optical_flow.select_features

    def no_select(*args, **kwargs):
        raise AssertionError("select_features must not be called in LOCK")

    tracker._optical_flow.select_features = no_select
    result = tracker.update(_gray(), _gray(8, 8), True)
    assert result.state is TrackingState.LOCK
    assert tracker._fsm.confirmation_count == 0
    tracker.update(_gray(), _gray(8, 8), True)
    tracker.update(_gray(), _gray(8, 8), True)
    result = tracker.update(_gray(), _gray(8, 8), True)
    tracker._optical_flow.select_features = orig_select
    assert result.state is TrackingState.READ
    assert tracker._fsm.confirmation_count == 0
    assert reader.n_read == 0
    assert detector.n_detect == 4


def test_lock_missing_detection_consumes_miss_counter():
    grid = _stub_grid()
    detector = QueueDetector([grid, None])
    tracker = Tracker(detector, RaisingReader())
    tracker.update(_gray(), _gray(8, 8), True)
    assert tracker._fsm.state is TrackingState.LOCK
    result = tracker.update(_gray(), _gray(8, 8), True)
    assert result.state is TrackingState.LOCK
    assert tracker._fsm.lock_miss_count == 1
    assert tracker._fsm.confirmation_count == 0
    assert tracker._grid is grid


def test_lock_blur_does_not_consume_misses_or_confirmations():
    grid = _stub_grid()
    detector = QueueDetector([grid, grid])
    tracker = Tracker(
        detector,
        RaisingReader(),
        fsm_config=TrackingStateMachineConfig(lock_confirmations=3),
    )
    tracker.update(_gray(), _gray(8, 8), True)
    tracker.update(_gray(), _gray(8, 8), True)
    assert tracker._fsm.confirmation_count == 1
    assert tracker._fsm.lock_miss_count == 0
    events, _obs = _record_fsm_events(tracker._fsm)
    n_before = detector.n_detect
    result = tracker.update(_gray(), _gray(8, 8), False)
    assert detector.n_detect == n_before
    assert events == []
    assert result.state is TrackingState.LOCK
    assert tracker._fsm.confirmation_count == 1
    assert tracker._fsm.lock_miss_count == 0


def test_excessive_corner_motion_resets_confirmations_without_miss():
    first = _stub_grid(shift=0.0)
    moved = _stub_grid(shift=8.1)
    detector = QueueDetector([first, first, moved])
    tracker = Tracker(
        detector,
        RaisingReader(),
        fsm_config=TrackingStateMachineConfig(lock_confirmations=3),
    )
    tracker.update(_gray(), _gray(8, 8), True)
    tracker.update(_gray(), _gray(8, 8), True)
    assert tracker._fsm.confirmation_count == 1
    events, obs = _record_fsm_events(tracker._fsm)
    result = tracker.update(_gray(), _gray(8, 8), True)
    assert events == ["on_lock_confirmation"]
    assert obs[0].valid is True
    assert obs[0].corner_motion_px == pytest.approx(8.1)
    assert result.state is TrackingState.LOCK
    assert tracker._fsm.confirmation_count == 0
    assert tracker._fsm.lock_miss_count == 0
    np.testing.assert_allclose(tracker._lock_corners, moved.corners)


def test_motion_equal_to_threshold_is_accepted():
    first = _stub_grid(shift=0.0)
    equal = _stub_grid(shift=8.0)
    detector = QueueDetector([first, first, equal])
    tracker = Tracker(
        detector,
        RaisingReader(),
        fsm_config=TrackingStateMachineConfig(lock_confirmations=2),
    )
    tracker.update(_gray(), _gray(8, 8), True)
    tracker.update(_gray(), _gray(8, 8), True)
    result = tracker.update(_gray(), _gray(8, 8), True)
    assert result.state is TrackingState.READ
    assert tracker._fsm.lock_miss_count == 0


def test_dimension_mismatch_is_valid_and_resets_confirmation():
    first = _stub_grid(rows=10, cols=10)
    changed = _stub_grid(rows=12, cols=10)
    detector = QueueDetector([first, first, changed])
    tracker = Tracker(
        detector,
        RaisingReader(),
        fsm_config=TrackingStateMachineConfig(lock_confirmations=3),
    )
    tracker.update(_gray(), _gray(8, 8), True)
    tracker.update(_gray(), _gray(8, 8), True)
    assert tracker._fsm.confirmation_count == 1
    result = tracker.update(_gray(), _gray(8, 8), True)
    assert result.state is TrackingState.LOCK
    assert tracker._fsm.confirmation_count == 0
    assert tracker._fsm.lock_miss_count == 0
    assert tracker._fsm.expected_rows == 12
    assert tracker._fsm.expected_cols == 10
    assert tracker._grid is changed


def test_align_value_error_is_handled_as_miss():
    good = _stub_grid()
    bad = _stub_grid()
    bad.corners = np.zeros((3, 2), np.float32)
    detector = QueueDetector([good, good, bad])
    tracker = Tracker(
        detector,
        RaisingReader(),
        fsm_config=TrackingStateMachineConfig(lock_confirmations=3),
    )
    tracker.update(_gray(), _gray(8, 8), True)
    tracker.update(_gray(), _gray(8, 8), True)
    stored = tracker._lock_corners.copy()
    result = tracker.update(_gray(), _gray(8, 8), True)
    assert result.state is TrackingState.LOCK
    assert tracker._fsm.lock_miss_count == 1
    assert tracker._fsm.confirmation_count == 0
    np.testing.assert_array_equal(tracker._lock_corners, stored)
    assert tracker._grid is good


def test_lock_does_not_run_optical_flow_or_recognition():
    grid = _stub_grid()
    detector = RepeatDetector(grid)
    reader = RaisingReader()
    tracker = Tracker(
        detector,
        reader,
        fsm_config=TrackingStateMachineConfig(lock_confirmations=3),
    )
    _forbid_track(tracker._optical_flow)

    def no_select(*args, **kwargs):
        raise AssertionError("select_features must not be called in LOCK")

    tracker._optical_flow.select_features = no_select
    tracker.update(_gray(), _gray(8, 8), True)
    tracker.update(_gray(), _gray(8, 8), True)
    assert tracker._fsm.state is TrackingState.LOCK
    assert reader.n_read == 0


def test_lock_to_read_does_not_run_read_handler_same_frame():
    grid = _stub_grid()
    detector = RepeatDetector(grid)
    tracker = Tracker(
        detector,
        RaisingReader(),
        fsm_config=TrackingStateMachineConfig(lock_confirmations=1),
    )
    tracker.update(_gray(), _gray(8, 8), True)
    handlers = _spy_handlers(tracker)
    result = tracker.update(_gray(), _gray(8, 8), True)
    assert result.state is TrackingState.READ
    assert handlers == ["_step_lock"]


# --- READ ---


def test_read_does_not_call_detector():
    grid = _stub_grid()
    rec = _make_rec(["AB", "CD"])
    detector = QueueDetector([grid, grid])
    reader = QueueReader([rec])
    tracker = Tracker(
        detector,
        reader,
        fsm_config=TrackingStateMachineConfig(lock_confirmations=1),
    )
    tracker.update(_gray(), _gray(8, 8), True)
    tracker.update(_gray(), _gray(8, 8), True)
    assert tracker._fsm.state is TrackingState.READ
    n_detect = detector.n_detect
    _forbid_track(tracker._optical_flow)
    tracker.update(_gray(), _gray(8, 8), True)
    assert detector.n_detect == n_detect


def test_read_missing_grid_fails_without_calling_reader():
    reader = RaisingReader()
    detector = QueueDetector([])
    tracker = Tracker(
        detector,
        reader,
        fsm_config=TrackingStateMachineConfig(lock_confirmations=1),
    )
    tracker._fsm.on_search_result(GridObservation(valid=True, rows=10, cols=10))
    tracker._fsm.on_lock_confirmation(GridObservation(valid=True, rows=10, cols=10))
    assert tracker._fsm.state is TrackingState.READ
    assert tracker._grid is None
    events, obs = _record_fsm_events(tracker._fsm)
    result = tracker.update(_gray(), _gray(8, 8), True)
    assert reader.n_read == 0
    assert detector.n_detect == 0
    assert events == ["on_read_result"]
    assert obs[0].success is False
    assert result.state is TrackingState.READ


def test_read_blur_does_not_consume_retries():
    grid = _stub_grid()
    detector = QueueDetector([grid, grid])
    reader = QueueReader([_make_rec(["AB", "CD"])])
    tracker = Tracker(
        detector,
        reader,
        fsm_config=TrackingStateMachineConfig(lock_confirmations=1),
    )
    tracker.update(_gray(), _gray(8, 8), True)
    tracker.update(_gray(), _gray(8, 8), True)
    events, _obs = _record_fsm_events(tracker._fsm)
    result = tracker.update(_gray(), _gray(8, 8), False)
    assert reader.n_read == 0
    assert events == []
    assert result.state is TrackingState.READ
    assert tracker._fsm.read_fail_count == 0
    assert tracker._identity.rows is None


def test_successful_read_ingests_once_and_enters_track():
    grid = _stub_grid()
    rec = _make_rec(["AB", "CD"])
    detector = QueueDetector([grid, grid])
    reader = QueueReader([rec])
    tracker = Tracker(
        detector,
        reader,
        words=["AB"],
        fsm_config=TrackingStateMachineConfig(lock_confirmations=1),
    )
    tracker.update(_gray(), _gray(8, 8), True)
    tracker.update(_gray(), _gray(8, 8), True)
    handlers = _spy_handlers(tracker)
    _forbid_track(tracker._optical_flow)
    result = tracker.update(_gray(), _gray(8, 8), True)
    assert handlers == ["_step_read"]
    assert result.state is TrackingState.TRACK
    assert tracker._fsm.state is TrackingState.TRACK
    assert reader.n_read == 1
    assert reader.calls[0][2] is None
    assert tracker._voter.snapshot().n_frames == 1
    assert tracker._voter.orientation == (0, False)
    assert tracker._identity.rows == 2
    assert tracker._recognition is rec
    assert tracker._vote is not None
    assert result.did_recognition is True
    assert tracker._stats.n_recognitions == 1
    assert tracker._prev_gray is not None
    assert tracker._prev_points is not None
    assert tracker._prev_points.ndim == 2
    assert tracker._prev_points.shape[1] == 2


def test_blank_recognition_does_not_ingest_or_lock_identity():
    grid = _stub_grid()
    rec = _make_rec(["AB", "CD"], blanks={(0, 0), (0, 1), (1, 0), (1, 1)})
    detector = QueueDetector([grid, grid])
    reader = QueueReader([rec])
    tracker = Tracker(
        detector,
        reader,
        fsm_config=TrackingStateMachineConfig(lock_confirmations=1),
    )
    tracker.update(_gray(), _gray(8, 8), True)
    tracker.update(_gray(), _gray(8, 8), True)
    result = tracker.update(_gray(), _gray(8, 8), True)
    assert result.state is TrackingState.READ
    assert tracker._voter.orientation is None
    assert tracker._voter.snapshot().n_frames == 0
    assert tracker._identity.rows is None
    assert tracker._fsm.read_fail_count == 1
    assert tracker._prev_points is None


def test_malformed_recognition_does_not_ingest_or_lock_identity():
    grid = _stub_grid()
    rec = _make_rec(["AB", "CD"])
    rec.readings[0][0] = None
    detector = QueueDetector([grid, grid])
    reader = QueueReader([rec])
    tracker = Tracker(
        detector,
        reader,
        fsm_config=TrackingStateMachineConfig(lock_confirmations=1),
    )
    tracker.update(_gray(), _gray(8, 8), True)
    tracker.update(_gray(), _gray(8, 8), True)
    frame_id = "retry-id"
    result = tracker.update(_gray(), _gray(8, 8), True, frame_id=frame_id)
    assert result.state is TrackingState.READ
    assert tracker._voter.orientation is None
    assert tracker._identity.rows is None
    assert tracker._fsm.read_fail_count == 1


def test_invalid_matrix_shape_surfaces_contract_error():
    grid = _stub_grid()
    base = _make_rec(["AB", "CD"])
    rec = _BadShapeRec(
        base.rotation_deg,
        base.mirrored,
        base.rows,
        base.cols,
        base.readings,
        base.warped_index,
        base.orientation_info,
        base.cell_size,
    )
    detector = QueueDetector([grid, grid])
    reader = QueueReader([rec])
    tracker = Tracker(
        detector,
        reader,
        fsm_config=TrackingStateMachineConfig(lock_confirmations=1),
    )
    tracker.update(_gray(), _gray(8, 8), True)
    tracker.update(_gray(), _gray(8, 8), True)
    with pytest.raises(ValueError, match="matrix shape"):
        tracker.update(_gray(), _gray(8, 8), True)
    assert tracker._fsm.state is TrackingState.READ
    assert tracker._voter.orientation is None
    assert tracker._identity.rows is None


def test_matrix_letter_mismatch_surfaces_contract_error():
    grid = _stub_grid()
    base = _make_rec(["AB", "CD"])
    rec = _MismatchRec(
        base.rotation_deg,
        base.mirrored,
        base.rows,
        base.cols,
        base.readings,
        base.warped_index,
        base.orientation_info,
        base.cell_size,
    )
    detector = QueueDetector([grid, grid])
    reader = QueueReader([rec])
    tracker = Tracker(
        detector,
        reader,
        fsm_config=TrackingStateMachineConfig(lock_confirmations=1),
    )
    tracker.update(_gray(), _gray(8, 8), True)
    tracker.update(_gray(), _gray(8, 8), True)
    with pytest.raises(ValueError, match="does not match readings"):
        tracker.update(_gray(), _gray(8, 8), True)
    assert tracker._fsm.state is TrackingState.READ
    assert tracker._identity.rows is None


def test_read_bootstraps_identity_from_upright_matrix_at_rotation_90():
    warp = _stub_grid(rows=4, cols=3)
    rec = _make_rec(_identity_letters(), rotation_deg=90, mirrored=False)
    assert rec.rows == 3 and rec.cols == 4
    assert rec.k == 1
    detector = QueueDetector([warp, warp])
    reader = QueueReader([rec])
    tracker = Tracker(
        detector,
        reader,
        fsm_config=TrackingStateMachineConfig(lock_confirmations=1),
    )
    lock_from_voter_calls = []
    orig_lfv = tracker._identity.lock_from_voter

    def wrapped_lfv(*args, **kwargs):
        lock_from_voter_calls.append(1)
        return orig_lfv(*args, **kwargs)

    tracker._identity.lock_from_voter = wrapped_lfv
    tracker.update(_gray(), _gray(8, 8), True)
    tracker.update(_gray(), _gray(8, 8), True)
    _forbid_track(tracker._optical_flow)
    result = tracker.update(_gray(), _gray(8, 8), True)
    assert result.state is TrackingState.TRACK
    assert lock_from_voter_calls == []
    assert tracker._identity.rows == rec.rows
    assert tracker._identity.cols == rec.cols
    assert tracker._identity.orientation == (rec.k, rec.mirrored)
    assert tracker._identity.orientation == tracker._voter.orientation
    np.testing.assert_array_equal(tracker._identity._matrix, rec.matrix)
    np.testing.assert_array_equal(
        rec.matrix,
        np.array([[c.letter for c in row] for row in rec.readings]),
    )
    assert rec.matrix.shape == (rec.rows, rec.cols)
    decision = tracker._identity.evaluate(
        IdentityObservation(state=TrackingState.TRACK, recognition=rec)
    )
    assert decision.label is IdentityLabel.SAME
    assert decision.score_a == 0.0


def test_empty_of_points_still_enter_track_with_identity_and_prev_gray():
    grid = _stub_grid()
    rec = _make_rec(["AB", "CD"])
    detector = QueueDetector([grid, grid])
    reader = QueueReader([rec])
    tracker = Tracker(
        detector,
        reader,
        fsm_config=TrackingStateMachineConfig(lock_confirmations=1),
    )
    tracker.update(_gray(), _gray(8, 8), True)
    tracker.update(_gray(), _gray(8, 8), True)

    def empty_select(*args, **kwargs):
        return np.zeros((0, 2), np.float32)

    tracker._optical_flow.select_features = empty_select
    _forbid_track(tracker._optical_flow)
    result = tracker.update(_gray(), _gray(8, 8), True)
    assert result.state is TrackingState.TRACK
    assert tracker._identity.rows == 2
    assert tracker._prev_gray is not None
    assert tracker._prev_points.shape == (0, 2)
    assert tracker._prev_points.dtype == np.float32


def test_select_features_cv2_error_matches_empty_points_success():
    grid = _stub_grid()
    rec = _make_rec(["AB", "CD"])
    detector = QueueDetector([grid, grid])
    reader = QueueReader([rec])
    tracker = Tracker(
        detector,
        reader,
        fsm_config=TrackingStateMachineConfig(lock_confirmations=1),
    )
    tracker.update(_gray(), _gray(8, 8), True)
    tracker.update(_gray(), _gray(8, 8), True)

    def boom(*args, **kwargs):
        raise _cv2_error()

    tracker._optical_flow.select_features = boom
    _forbid_track(tracker._optical_flow)
    result = tracker.update(_gray(), _gray(8, 8), True)
    assert result.state is TrackingState.TRACK
    assert tracker._fsm.read_fail_count == 0
    assert tracker._identity.rows == 2
    assert tracker._prev_gray is not None
    assert tracker._prev_points.shape == (0, 2)


def test_select_features_type_error_propagates_without_locking_identity():
    grid = _stub_grid()
    rec = _make_rec(["AB", "CD"])
    detector = QueueDetector([grid, grid])
    reader = QueueReader([rec])
    tracker = Tracker(
        detector,
        reader,
        fsm_config=TrackingStateMachineConfig(lock_confirmations=1),
    )
    tracker.update(_gray(), _gray(8, 8), True)
    tracker.update(_gray(), _gray(8, 8), True)

    def boom(*args, **kwargs):
        raise TypeError("programming error")

    tracker._optical_flow.select_features = boom
    with pytest.raises(TypeError, match="programming error"):
        tracker.update(_gray(), _gray(8, 8), True)
    assert tracker._fsm.state is TrackingState.READ
    assert tracker._identity.rows is None
    assert tracker._prev_points is None
    assert tracker._voter.orientation is not None
    assert tracker._voter.snapshot().n_frames == 1


def test_optical_flow_track_is_never_called_during_read():
    grid = _stub_grid()
    rec = _make_rec(["AB", "CD"])
    detector = QueueDetector([grid, grid])
    reader = QueueReader([rec])
    tracker = Tracker(
        detector,
        reader,
        fsm_config=TrackingStateMachineConfig(lock_confirmations=1),
    )
    tracker.update(_gray(), _gray(8, 8), True)
    tracker.update(_gray(), _gray(8, 8), True)
    _forbid_track(tracker._optical_flow)
    result = tracker.update(_gray(), _gray(8, 8), True)
    assert result.state is TrackingState.TRACK


def test_read_cv2_error_is_failed_read():
    grid = _stub_grid()
    detector = QueueDetector([grid, grid])
    reader = QueueReader([_cv2_error("read failed")])
    tracker = Tracker(
        detector,
        reader,
        fsm_config=TrackingStateMachineConfig(lock_confirmations=1),
    )
    tracker.update(_gray(), _gray(8, 8), True)
    tracker.update(_gray(), _gray(8, 8), True)
    result = tracker.update(_gray(), _gray(8, 8), True)
    assert result.state is TrackingState.READ
    assert tracker._fsm.read_fail_count == 1
    assert tracker._identity.rows is None
    assert tracker._stats.n_recognitions == 1


# --- Lifecycle and statistics ---


def test_lock_miss_limit_clears_lifecycle_and_preserves_stats():
    grid = _stub_grid()
    rec = _make_rec(["AB", "CD"])
    detector = QueueDetector([grid, None, None])
    tracker = Tracker(
        detector,
        RaisingReader(),
        fsm_config=TrackingStateMachineConfig(
            lock_confirmations=3,
            lock_miss_limit=2,
        ),
    )
    tracker.update(_gray(), _gray(8, 8), True)
    assert tracker._fsm.state is TrackingState.LOCK
    tracker._voter.ingest(rec, _ok_validation(), 1)
    tracker._identity.lock(2, 2, rec.matrix, tracker._voter.orientation)
    tracker._prev_gray = np.ones((8, 8), np.uint8)
    tracker._prev_points = np.ones((3, 2), np.float32)
    tracker._recognition = rec
    tracker._vote = object()
    tracker._word_results = [object()]
    n_frames = tracker._stats.n_frames
    tracker.update(_gray(), _gray(8, 8), True)
    result = tracker.update(_gray(), _gray(8, 8), True)
    assert result.state is TrackingState.SEARCH
    assert tracker._voter.orientation is None
    assert tracker._identity.rows is None
    assert tracker._grid is None
    assert tracker._recognition is None
    assert tracker._vote is None
    assert tracker._word_results is None
    assert tracker._prev_gray is None
    assert tracker._prev_points is None
    assert tracker._lock_corners is None
    assert tracker._stats.n_frames == n_frames + 2
    assert tracker._stats.n_frames > 0


def test_search_to_search_does_not_clear_lifecycle_state():
    detector = QueueDetector([None, None])
    tracker = Tracker(detector, RaisingReader())
    tracker.update(_gray(), _gray(8, 8), True)
    rec = _make_rec(["AB", "CD"])
    tracker._voter.ingest(rec, _ok_validation(), 1)
    tracker._identity.lock(2, 2, rec.matrix, tracker._voter.orientation)
    tracker._grid = object()
    tracker._recognition = rec
    result = tracker.update(_gray(), _gray(8, 8), True)
    assert result.state is TrackingState.SEARCH
    assert tracker._voter.orientation is not None
    assert tracker._identity.rows == 2
    assert tracker._grid is not None
    assert tracker._recognition is rec


def test_frame_local_flags_reset_every_update_including_invalid_gray():
    grid = _stub_grid()
    detector = QueueDetector([grid])
    tracker = Tracker(detector, RaisingReader())
    result = tracker.update(_gray(), _gray(8, 8), True)
    assert result.did_full_detect is True
    assert result.detect_kind == "search"
    assert result.state is TrackingState.LOCK
    later = tracker.update(None, _gray(8, 8), True)
    assert later.did_full_detect is False
    assert later.did_recognition is False
    assert later.detect_kind == "none"
    assert later.reason == ""
    assert later.grid is grid
    assert later.state is TrackingState.LOCK


def test_next_frame_after_read_success_dispatches_only_track():
    grid = _stub_grid()
    rec = _make_rec(["AB", "CD"])
    detector = QueueDetector([grid, grid, _stub_grid()])
    reader = QueueReader([rec])
    tracker = Tracker(
        detector,
        reader,
        fsm_config=TrackingStateMachineConfig(lock_confirmations=1),
    )
    tracker.update(_gray(), _gray(8, 8), True)
    tracker.update(_gray(), _gray(8, 8), True)
    tracker.update(_gray(), _gray(8, 8), True)
    assert tracker._fsm.state is TrackingState.TRACK
    n_detect = detector.n_detect
    n_read = reader.n_read
    handlers = _spy_handlers(tracker)
    events, _obs = _record_fsm_events(tracker._fsm)
    result = tracker.update(_gray(), _gray(8, 8), True)
    assert handlers == ["_step_track"]
    assert events == ["on_track_validation"]
    # Black frames have nothing to track, so the pose must not be trusted.
    assert result.state is TrackingState.LOST
    assert detector.n_detect == n_detect
    assert reader.n_read == n_read


def _ok_validation():
    from ar_wordsearch.tracking.models import ValidationResult

    return ValidationResult(decision=ValidationDecision.OK)
