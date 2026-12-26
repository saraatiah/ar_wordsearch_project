"""Task 7.1–7.5: Tracker orchestrator.

Owns the tracking pipeline objects, per-frame dispatch, and result
contracts. Task 7.2 implements SEARCH, LOCK, and READ. Task 7.3 implements
the TRACK pose update. Task 7.4 adds voting and paper identity to TRACK.
Task 7.5 adds recovery from LOST.

Tracking anchor
---------------
``_grid``, ``_prev_gray``, and ``_prev_points`` describe one and the same
frame. Optical flow measures motion *from* ``_prev_gray``, and that motion is
applied *to* ``_grid``, so mixing frames would add a constant pose error that
validation cannot see. They are therefore only ever replaced together.

Reading in TRACK
----------------
Letters are re-read only on a few trusted frames: close together until the
vote window is full, then rarely, to notice a replaced paper. Each read is
first compared with the locked paper. The same (or an uncertain) paper votes;
a different one must be seen on two reads in a row, and then restarts at LOCK.
Words are searched again only when a voted letter really changed.

A paper swapped between two frames never gets that far: its letters do not
match the anchor, so the pose check fails first and the tracker enters LOST.

Recovery in LOST
----------------
Each sharp frame first tries optical flow from the last trusted anchor, which
is enough when the paper was only covered for a moment. Otherwise the grid is
detected and read again: the same paper goes back to TRACK and keeps its votes
and words, and a different one (two reads in a row) restarts at LOCK. Frames
that settle nothing, blurry ones included, count towards the timeout to SEARCH.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from typing import Hashable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from ar_wordsearch.grid.detection import GridDetector, GridResult, refit_bend
from ar_wordsearch.recognition.confidence import CellReading
from ar_wordsearch.recognition.letter_reader import LetterReader, RecognitionResult
from ar_wordsearch.recognition.templates import LETTERS
from ar_wordsearch.search.word_search import WordResult, search_words
from ar_wordsearch.tracking.models import (
    MotionResult,
    TrackingState,
    TrackingStats,
    ValidationDecision,
    ValidationResult,
    VoteSnapshot,
)
from ar_wordsearch.tracking.motion_estimator import (
    MotionEstimator,
    MotionEstimatorConfig,
    align_corners,
)
from ar_wordsearch.tracking.optical_flow import OpticalFlow, OpticalFlowConfig
from ar_wordsearch.tracking.paper_swap import (
    IdentityDecision,
    IdentityLabel,
    IdentityObservation,
    PaperIdentity,
    PaperIdentityConfig,
    apply_identity_decision,
)
from ar_wordsearch.tracking.pose_refiner import (
    MIN_MATCHING_CELLS,
    matching_cell_fraction,
    refine_pose,
)
from ar_wordsearch.tracking.state_machine import (
    GridObservation,
    PaperReplacement,
    ReadOutcome,
    RecoveryObservation,
    TrackingStateMachine,
    TrackingStateMachineConfig,
    TransitionResult,
)
from ar_wordsearch.tracking.tracking_validator import (
    TrackingValidator,
    TrackingValidatorConfig,
)
from ar_wordsearch.tracking.voting import TemporalVoter, TemporalVoterConfig

_LETTERS = frozenset(LETTERS)
_ALIGN_FAILED = object()
_READ_OK_VALIDATION = "read_frame"
# Re-select features once fewer than this fraction of the last selection is
# still tracked as RANSAC inliers.
_REPLENISH_RATIO = 0.7
# Trusted TRACK frames between two reads. A read costs 23-55 ms, so it cannot
# run on every frame: the vote window fills within about a second, and after
# that a read every ~2 s at 15 FPS is enough to notice a replaced paper.
_VOTE_INTERVAL = 3
_IDENTITY_INTERVAL = 30
# Consecutive reads that must call the paper different before it is replaced.
_REPLACED_CONFIRMATIONS = 2
# A letter that disagrees with the current one votes only if its confidence is
# at most this much lower. Under a hand the reader still returns letters, but
# typically at ~0.65, against ~0.99 for the letter that was there before. 0.05
# lets 1% of those through (0.10: 7%). Measure again if T3 confidences change.
_DISAGREE_SLACK = 0.05


@dataclass
class TrackerFrameResult:
    """Per-frame tracker output. ``stats`` is a copy of internal counters."""

    state: TrackingState
    grid: Optional[GridResult]
    validation: Optional[ValidationResult]
    motion: Optional[MotionResult]
    vote: Optional[VoteSnapshot]
    recognition: Optional[RecognitionResult]
    words: Optional[List[WordResult]]
    identity: Optional[IdentityDecision]
    stats: TrackingStats
    reason: str
    did_full_detect: bool
    did_recognition: bool
    detect_kind: str


class Tracker:
    """Orchestrates T4 tracking. See the module docstring."""

    def __init__(
        self,
        detector: GridDetector,
        reader: LetterReader,
        words: Sequence[str] = (),
        *,
        fsm_config: Optional[TrackingStateMachineConfig] = None,
        of_config: Optional[OpticalFlowConfig] = None,
        motion_config: Optional[MotionEstimatorConfig] = None,
        validator_config: Optional[TrackingValidatorConfig] = None,
        voter_config: Optional[TemporalVoterConfig] = None,
        identity_config: Optional[PaperIdentityConfig] = None,
    ) -> None:
        self._detector = detector
        self._reader = reader
        self._words = tuple(words)

        self._fsm = TrackingStateMachine(fsm_config)
        self._fsm_config = self._fsm.config
        self._optical_flow = OpticalFlow(of_config)
        self._motion_estimator = MotionEstimator(motion_config)
        self._validator = TrackingValidator(validator_config)
        self._voter = TemporalVoter(voter_config)
        self._identity = PaperIdentity(identity_config)

        self._init_runtime_state()

    def update(
        self,
        gray,
        small_gray,
        is_good: bool,
        frame_id: Optional[Hashable] = None,
    ) -> TrackerFrameResult:
        """Advance one frame. Dispatches exactly one handler from the entry state."""
        self._frame_counter += 1
        self._stats.n_frames += 1
        if frame_id is None:
            frame_id = self._frame_counter
        self._last_frame_id = frame_id

        self._did_full_detect = False
        self._did_recognition = False
        self._detect_kind = "none"
        self._reason = ""

        if _invalid_gray(gray):
            return self._frame_result()

        entry = self._fsm.state
        handler = {
            TrackingState.SEARCH: self._step_search,
            TrackingState.LOCK: self._step_lock,
            TrackingState.READ: self._step_read,
            TrackingState.TRACK: self._step_track,
            TrackingState.LOST: self._step_lost,
        }[entry]
        tr = handler(gray, small_gray, is_good, frame_id)
        if is_good and entry is not TrackingState.SEARCH:
            self._stats.n_eligible_stable += 1
            self._stats.n_full_detect_eligible += self._did_full_detect
        if tr is not None:
            self._maybe_clear_on_search(tr)
        return self._frame_result()

    def reset(self) -> None:
        """Return to SEARCH with empty lifecycle state and zeroed statistics."""
        self._fsm = TrackingStateMachine(self._fsm_config)
        self._init_runtime_state()

    def force_read(self) -> bool:
        """Forget the tracked paper and read it again from scratch.

        Restarts at LOCK, so the grid, orientation, and letters are all new.
        Returns False, and does nothing, unless a paper is being tracked: in
        every other state a fresh read is already on its way.
        """
        if self._fsm.state is not TrackingState.TRACK:
            return False
        self._fsm.on_paper_replaced(PaperReplacement())
        self._clear_lifecycle_state()
        return True

    def _maybe_clear_on_search(self, tr: TransitionResult) -> None:
        """Clear lifecycle state on an accepted entry into SEARCH."""
        if not tr.accepted:
            return
        if tr.state is not TrackingState.SEARCH:
            return
        if tr.previous_state is TrackingState.SEARCH:
            return
        self._clear_lifecycle_state()

    def _step_search(self, gray, small_gray, is_good, frame_id):
        if not is_good:
            self._reason = "blurry_frame: holding SEARCH"
            return None
        grid = self._run_detect(gray, small_gray, "search")
        dims = _valid_grid_dims(grid)
        if dims is None:
            tr = self._fsm.on_search_result(
                GridObservation(valid=False, rows=0, cols=0)
            )
            self._reason = tr.reason
            return tr
        rows, cols = dims
        self._set_detected_grid(grid, gray)
        tr = self._fsm.on_search_result(
            GridObservation(
                valid=True,
                rows=rows,
                cols=cols,
                corner_motion_px=None,
            )
        )
        self._reason = tr.reason
        return tr

    def _step_lock(self, gray, small_gray, is_good, frame_id):
        if not is_good:
            self._reason = "blurry_frame: holding LOCK"
            return None
        grid = self._run_detect(gray, small_gray, "lock")
        dims = _valid_grid_dims(grid)
        if dims is None:
            tr = self._fsm.on_lock_confirmation(
                GridObservation(valid=False, rows=0, cols=0)
            )
            self._reason = tr.reason
            return tr

        motion, aligned = self._lock_corner_motion(grid)
        if motion is _ALIGN_FAILED:
            tr = self._fsm.on_lock_confirmation(
                GridObservation(valid=False, rows=0, cols=0)
            )
            self._reason = tr.reason
            return tr

        rows, cols = dims
        tr = self._fsm.on_lock_confirmation(
            GridObservation(
                valid=True,
                rows=rows,
                cols=cols,
                corner_motion_px=motion,
            )
        )
        self._set_detected_grid(grid, gray)
        if aligned is None:
            self._lock_corners = _copy_corners(grid.corners)
        else:
            self._lock_corners = _copy_corners(aligned)
        self._reason = tr.reason
        return tr

    def _step_read(self, gray, small_gray, is_good, frame_id):
        if not is_good:
            self._reason = "blurry_frame: holding READ"
            return None
        grid = self._grid
        if _valid_grid_dims(grid) is None:
            return self._fail_read("no_grid")

        rec, problem = self._read_letters(grid, orientation=None)
        if rec is None:
            return self._fail_read(problem)

        n_before = self._voter.snapshot().n_frames
        validation = ValidationResult(
            decision=ValidationDecision.OK,
            reason=_READ_OK_VALIDATION,
        )
        snap = self._voter.ingest(rec, validation, frame_id)
        accepted = (
            self._voter.orientation is not None
            and snap.n_frames == n_before + 1
        )
        if not accepted:
            return self._fail_read("ingest_rejected")

        self._start_anchor()
        self._lock_identity_from_read(rec, snap)

        self._recognition = rec
        self._vote = snap
        self._word_results = search_words(self._words, rec)
        self._validation = validation
        self._identity_decision = None
        self._n_different = 0
        self._frames_since_read = 0

        tr = self._fsm.on_read_result(ReadOutcome(success=True))
        self._reason = tr.reason
        return tr

    def _step_track(self, gray, small_gray, is_good, frame_id):
        """Update the pose by optical flow, and re-read letters when due.

        Never runs full detection.

        A blurry frame (``hold``) still moves the pose, because a moving paper
        is usually a blurry one, but it is never read.
        """
        validation = self._track_pose(gray, is_good)
        if validation.decision is ValidationDecision.FAIL:
            self._stats.n_track_fail += 1

        tr = self._fsm.on_track_validation(validation)
        self._reason = f"{tr.reason} ({validation.reason})"
        if validation.decision is ValidationDecision.OK:
            self._frames_since_read += 1
            if self._frames_since_read >= self._read_interval():
                return self._read_in_track(validation, frame_id) or tr
        return tr

    def _track_pose(self, gray, is_good) -> ValidationResult:
        """Follow the paper from the anchor.

        The whole anchor moves to this frame when the motion is valid and the
        same letters are still under it. Otherwise it stays on the last frame
        where that was true, and the next frame is tracked from there.
        """
        start = time.perf_counter()
        tracked = self._optical_flow.track(self._prev_gray, gray, self._prev_points)
        after_flow = time.perf_counter()
        motion = self._motion_estimator.estimate(self._grid, tracked, gray)
        validation = self._validator.validate(motion, tracked, is_good)
        on_letters = False
        if validation.decision is not ValidationDecision.FAIL:
            checked = self._check_letters(motion.grid, validation)
            on_letters = checked is validation
            if validation.decision is ValidationDecision.OK:
                validation = checked
        self._motion = motion
        self._validation = validation
        if on_letters:
            grid = refine_pose(self._reference, motion.grid, gray, self._optical_flow)
            if validation.decision is ValidationDecision.OK:
                grid = _refit_bend(grid, gray)
            self._advance_anchor(gray, grid, tracked.curr[motion.inliers])
        self._stats.of_ms += (after_flow - start) * 1000
        self._stats.motion_ms += (time.perf_counter() - after_flow) * 1000
        return validation

    def _read_interval(self) -> int:
        if self._n_different:
            return 1
        if self._voter.snapshot().n_frames < self._voter.config.window_size:
            return _VOTE_INTERVAL
        return _IDENTITY_INTERVAL

    def _read_in_track(self, validation, frame_id) -> Optional[TransitionResult]:
        """Read the tracked grid once: check the paper, then vote.

        Returns a transition only when the paper was replaced. An unusable
        read changes nothing and is tried again after the normal interval.
        """
        self._frames_since_read = 0
        rec, _problem = self._read_letters(self._grid, self._voter.orientation)
        if rec is None:
            self._n_different = 0
            return None

        decision = self._identity.evaluate(
            IdentityObservation(
                state=TrackingState.TRACK,
                recognition=rec,
                validation=validation,
                tracking_valid=True,
            )
        )
        self._identity_decision = decision
        if decision.label is IdentityLabel.DIFFERENT:
            self._n_different += 1
            if self._n_different < _REPLACED_CONFIRMATIONS:
                return None
            return self._replace_paper(decision)
        self._n_different = 0
        self._vote_letters(rec, validation, frame_id)
        return None

    def _vote_letters(self, rec, validation, frame_id) -> None:
        evidence = _drop_weak_disagreements(rec, self._recognition)
        snap = self._voter.ingest(evidence, validation, frame_id)
        if snap.matrix.shape != (rec.rows, rec.cols):
            return
        self._vote = snap
        if snap.changed:
            self._identity.lock_from_voter(self._voter)
        self._apply_votes(rec, snap)

    def _replace_paper(self, decision: IdentityDecision) -> TransitionResult:
        """Drop everything known about the old paper and restart at LOCK."""
        tr = apply_identity_decision(decision, self._fsm, self._voter, self._identity)
        self._clear_lifecycle_state()
        self._identity_decision = decision
        self._reason = f"{tr.reason} ({decision.reason})"
        return tr

    def _apply_votes(self, rec: RecognitionResult, snap: VoteSnapshot) -> None:
        """Show the voted letters; search again only if a letter changed."""
        before = self._recognition
        voted = _voted_recognition(before, rec, snap)
        self._recognition = voted
        if not np.array_equal(voted.matrix, before.matrix):
            self._word_results = search_words(self._words, voted)

    def _step_lost(self, gray, small_gray, is_good, frame_id):
        """Look for the lost paper; see "Recovery in LOST" above."""
        if not is_good:
            return self._still_lost("blurry_frame")
        if self._track_pose(gray, is_good).decision is ValidationDecision.OK:
            # Flow does not read letters, so have the next frame check them.
            self._frames_since_read = _IDENTITY_INTERVAL
            return self._recovered("tracked from last pose")

        grid = self._run_detect(gray, small_gray, "lost")
        if _valid_grid_dims(grid) is None:
            return self._still_lost("no_grid")
        rec, problem = self._read_letters(grid, orientation=None)
        if rec is None:
            return self._still_lost(problem)

        decision = self._identity.evaluate(
            IdentityObservation(
                state=TrackingState.LOST, recognition=rec, tracking_valid=True
            )
        )
        self._identity_decision = decision
        if decision.label is IdentityLabel.DIFFERENT:
            if self._n_different + 1 >= _REPLACED_CONFIRMATIONS:
                return self._replace_paper(decision)
            return self._still_lost(decision.reason, self._n_different + 1)
        if decision.label is not IdentityLabel.SAME:
            return self._still_lost(decision.reason)

        self._set_detected_grid(grid, gray)
        self._start_anchor()
        # The corners may come in another order, e.g. after turning the paper.
        self._voter.reorient((rec.k, rec.mirrored))
        self._identity.lock_from_voter(self._voter)
        self._validation = ValidationResult(
            decision=ValidationDecision.OK, reason="redetected"
        )
        self._vote_letters(rec, self._validation, frame_id)
        self._frames_since_read = 0
        return self._recovered("redetected")

    def _still_lost(self, detail: str, n_different: int = 0) -> TransitionResult:
        """Count one frame without a decision; the last one enters SEARCH."""
        self._n_different = n_different
        tr = self._fsm.on_lost_recovery(RecoveryObservation())
        self._reason = f"{tr.reason} ({detail})"
        return tr

    def _recovered(self, detail: str) -> TransitionResult:
        self._n_different = 0
        self._stats.n_recover += 1
        tr = self._fsm.on_lost_recovery(
            RecoveryObservation(same_paper=True, tracking_valid=True)
        )
        self._reason = f"{tr.reason} ({detail})"
        return tr

    def _start_anchor(self) -> None:
        """Track from the last detected grid, in the frame it was detected in.

        That may be an earlier frame than the current one: the paper can move
        between LOCK and READ, so tracking must start from there.
        """
        points = self._select_features(self._grid_gray, self._grid)
        self._prev_gray = self._grid_gray
        self._prev_points = points
        self._reference = self._grid.warped
        self._n_selected = len(points)

    def _set_detected_grid(self, grid: GridResult, gray) -> None:
        self._grid = grid
        self._grid_gray = np.array(gray, copy=True)

    def _check_letters(self, grid: GridResult, ok: ValidationResult) -> ValidationResult:
        """Fail a pose that is self-consistent but sits on the wrong letters."""
        matching = matching_cell_fraction(self._grid, grid)
        if matching >= MIN_MATCHING_CELLS:
            return ok
        return replace(
            ok,
            decision=ValidationDecision.FAIL,
            confidence=0.0,
            reason=(
                f"letter_mismatch: {matching:.2f} of cells unchanged < "
                f"{MIN_MATCHING_CELLS:.2f}"
            ),
        )

    def _advance_anchor(self, gray, grid: GridResult, points: np.ndarray) -> None:
        """Move pose, frame, and points to the current frame together."""
        if len(points) < _REPLENISH_RATIO * self._n_selected:
            fresh = self._select_features(gray, grid)
            if len(fresh) > len(points):
                points = fresh
            self._n_selected = len(points)
        self._grid = grid
        self._prev_gray = np.array(gray, copy=True)
        self._prev_points = points

    def _read_letters(self, grid: GridResult, orientation):
        """Run T3 once. Returns ``(result, "")`` or ``(None, reason)``."""
        self._did_recognition = True
        self._stats.n_recognitions += 1
        start = time.perf_counter()
        try:
            rec = self._reader.read_grid(grid, self._words, orientation=orientation)
        except cv2.error:
            return None, "read_failed"
        finally:
            self._stats.read_ms += (time.perf_counter() - start) * 1000
        problem = _classify_recognition(rec)
        return (rec, "") if problem == "ok" else (None, problem)

    def _run_detect(self, gray, small_gray, kind: str):
        self._did_full_detect = True
        self._detect_kind = kind
        start = time.perf_counter()
        try:
            return self._detector.detect(gray, small_gray)
        except cv2.error:
            return None
        finally:
            self._stats.detect_ms += (time.perf_counter() - start) * 1000

    def _lock_corner_motion(self, grid: GridResult):
        if self._lock_corners is None:
            return None, None
        try:
            aligned = align_corners(self._lock_corners, grid.corners)
        except ValueError:
            return _ALIGN_FAILED, None
        prev = np.asarray(self._lock_corners, np.float64).reshape(-1, 2)
        curr = np.asarray(aligned, np.float64).reshape(-1, 2)
        dist = np.linalg.norm(curr - prev, axis=1)
        return float(np.median(dist)), aligned

    def _select_features(self, gray, grid: GridResult) -> np.ndarray:
        try:
            points = self._optical_flow.select_features(gray, grid=grid)
        except (cv2.error, ValueError):
            return _empty_points()
        return _as_point_array(points)

    def _lock_identity_from_read(self, rec: RecognitionResult, snap: VoteSnapshot) -> None:
        if _snapshot_has_az(snap):
            self._identity.lock_from_voter(self._voter)
            return
        self._identity.lock(
            rec.rows,
            rec.cols,
            rec.matrix,
            self._voter.orientation,
        )

    def _fail_read(self, reason: str) -> TransitionResult:
        tr = self._fsm.on_read_result(ReadOutcome(success=False, reason=reason))
        self._reason = tr.reason
        return tr

    def _init_runtime_state(self) -> None:
        self._frame_counter = 0
        self._last_frame_id = None
        self._stats = TrackingStats()
        self._did_full_detect = False
        self._did_recognition = False
        self._detect_kind = "none"
        self._clear_lifecycle_state()

    def _clear_lifecycle_state(self) -> None:
        self._voter.reset()
        self._identity.clear()
        self._prev_gray = None
        self._prev_points = None
        self._n_selected = 0
        self._grid = None
        self._grid_gray = None
        self._reference = None
        self._lock_corners = None
        self._recognition = None
        self._vote = None
        self._word_results = None
        self._validation = None
        self._motion = None
        self._identity_decision = None
        self._n_different = 0
        self._frames_since_read = 0
        self._reason = ""

    def _frame_result(self) -> TrackerFrameResult:
        words = None if self._word_results is None else list(self._word_results)
        return TrackerFrameResult(
            state=self._fsm.state,
            grid=self._grid,
            validation=self._validation,
            motion=self._motion,
            vote=self._vote,
            recognition=self._recognition,
            words=words,
            identity=self._identity_decision,
            stats=replace(self._stats),
            reason=self._reason,
            did_full_detect=self._did_full_detect,
            did_recognition=self._did_recognition,
            detect_kind=self._detect_kind,
        )


def _refit_bend(grid: GridResult, gray: np.ndarray) -> GridResult:
    try:
        return refit_bend(grid, gray)
    except cv2.error:
        return grid


def _invalid_gray(gray) -> bool:
    if gray is None:
        return True
    try:
        arr = np.asarray(gray)
    except (TypeError, ValueError):
        return True
    if arr.size == 0:
        return True
    if arr.ndim != 2:
        return True
    height, width = arr.shape[:2]
    return height == 0 or width == 0


def _valid_grid_dims(grid) -> Optional[Tuple[int, int]]:
    if grid is None:
        return None
    try:
        rows = int(grid.rows)
        cols = int(grid.cols)
    except (TypeError, ValueError, AttributeError):
        return None
    if rows <= 0 or cols <= 0:
        return None
    return rows, cols


def _copy_corners(corners) -> Optional[np.ndarray]:
    if corners is None:
        return None
    arr = np.array(corners, dtype=np.float32, copy=True)
    return arr


def _empty_points() -> np.ndarray:
    return np.zeros((0, 2), np.float32)


def _as_point_array(points) -> np.ndarray:
    if points is None:
        return _empty_points()
    arr = np.asarray(points, dtype=np.float32)
    if arr.size == 0:
        return _empty_points()
    return arr.reshape(-1, 2)


def _parse_cell(cell: object) -> Optional[Tuple[str, float, bool]]:
    if cell is None:
        return None
    try:
        letter = str(cell.letter)
        confidence = float(cell.confidence)
        blank = bool(cell.blank)
    except (AttributeError, TypeError, ValueError):
        return None
    return letter, confidence, blank


def _classify_recognition(rec) -> str:
    """Return ``\"ok\"`` or a failed-read reason. Broken matrix contract raises."""
    if not isinstance(rec, RecognitionResult):
        return "invalid_recognition"
    try:
        rows = int(rec.rows)
        cols = int(rec.cols)
    except (TypeError, ValueError):
        return "invalid_dimensions"
    if rows <= 0 or cols <= 0:
        return "invalid_dimensions"
    readings = rec.readings
    if not isinstance(readings, list) or len(readings) != rows:
        return "malformed_readings"
    if not all(isinstance(row, list) and len(row) == cols for row in readings):
        return "malformed_readings"

    has_az = False
    for r in range(rows):
        for c in range(cols):
            parsed = _parse_cell(readings[r][c])
            if parsed is None:
                return "malformed_cell"
            letter, _confidence, blank = parsed
            if not blank and letter in _LETTERS:
                has_az = True
    if not has_az:
        return "no_letter_evidence"
    if not rec.reliable:
        return "unreliable_letters"

    matrix = rec.matrix
    if (
        not isinstance(matrix, np.ndarray)
        or matrix.ndim != 2
        or tuple(matrix.shape) != (rows, cols)
    ):
        raise ValueError(
            f"RecognitionResult.matrix shape {getattr(matrix, 'shape', None)} "
            f"does not match readings ({rows}, {cols})"
        )
    for r in range(rows):
        for c in range(cols):
            if str(matrix[r, c]) != str(readings[r][c].letter):
                raise ValueError(
                    "RecognitionResult.matrix does not match readings letters"
                )
    return "ok"


def _drop_weak_disagreements(
    rec: RecognitionResult, current: RecognitionResult
) -> RecognitionResult:
    """Copy of ``rec`` where letters that look like a hand cast no vote."""

    def keep(new: CellReading, old: CellReading) -> bool:
        return (
            new.letter == old.letter
            or old.blank
            or new.confidence >= old.confidence - _DISAGREE_SLACK
        )

    return _map_cells(
        rec, current, lambda new, old: new if keep(new, old) else replace(new, blank=True)
    )


def _voted_recognition(
    before: RecognitionResult, rec: RecognitionResult, snap: VoteSnapshot
) -> RecognitionResult:
    """Readings that agree with the vote; undecided cells stay as they were."""

    def pick(new: CellReading, old: CellReading) -> CellReading:
        letter = str(snap.matrix[new.row, new.col])
        if letter not in _LETTERS:
            return new if old.blank else old
        if new.letter == letter:
            return new
        if old.letter == letter:
            return old
        support = float(snap.confidence_map[new.row, new.col])
        return CellReading(new.row, new.col, letter, support, 0.0, [(letter, support)])

    return _map_cells(rec, before, pick)


def _map_cells(rec: RecognitionResult, other: RecognitionResult, pick) -> RecognitionResult:
    if (rec.rows, rec.cols) != (other.rows, other.cols):
        return rec
    readings = [
        [pick(new, old) for new, old in zip(new_row, old_row)]
        for new_row, old_row in zip(rec.readings, other.readings)
    ]
    return replace(rec, readings=readings)


def _snapshot_has_az(snap: VoteSnapshot) -> bool:
    matrix = getattr(snap, "matrix", None)
    if matrix is None:
        return False
    arr = np.asarray(matrix)
    if arr.ndim != 2 or arr.size == 0:
        return False
    return any(str(ch) in _LETTERS for ch in arr.ravel())
