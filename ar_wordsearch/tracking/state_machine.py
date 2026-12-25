"""Task 1: tracking state machine (events and transitions only).

The machine owns ``TrackingState`` and applies deterministic rules to
caller-supplied observations. It does not inspect frames, call OpenCV,
run optical flow, detect grids, recognize letters, or search words.

Transition summary
------------------
SEARCH
    No valid grid → remain SEARCH.
    Valid grid (rows > 0 and cols > 0) → LOCK. Stores expected dimensions
    and resets confirmation / miss counters to 0. The SEARCH detection does
    not count as a LOCK confirmation.

LOCK
    Needs ``lock_confirmations`` consecutive good confirmations (same
    dimensions, optional corner motion within threshold) to enter READ.
    Invalid/missing detection → remain LOCK, confirmation count = 0,
    miss count += 1. After ``lock_miss_limit`` consecutive misses → SEARCH.
    Dimension change → remain LOCK, confirmation count = 0, adopt the new
    dimensions, miss count = 0 (a grid is still present).
    Corner motion > ``corner_motion_threshold_px`` (only when the caller
    provides motion) → remain LOCK, confirmation count = 0, miss count
    unchanged. Equal-to-threshold motion is accepted.

READ
    The caller is expected to run recognition. The machine never does.
    Successful read → TRACK (read-fail count cleared).
    Unsuccessful read → read-fail count += 1. Remain READ while
    fail count < ``read_retry_limit``. On the failure that reaches
    ``read_retry_limit`` → LOCK with confirmation/miss counters reset and
    the last expected dimensions kept. ``read_retry_limit == 0`` leaves
    READ on the first unsuccessful result.

TRACK
    The caller is expected to track the existing grid. The machine never
    estimates motion.
    ``ValidationDecision.OK`` or ``HOLD`` → remain TRACK.
    ``ValidationDecision.FAIL`` → LOST (lost-frame count = 0).
    Paper/grid replacement → LOCK, confirmation/miss reset, expected
    dimensions taken from the event when valid.

LOST
    Same paper and valid tracking → TRACK.
    Different paper/grid with valid dimensions → LOCK (counters reset).
    Any other observation increments ``lost_frame_count``. When the count
    reaches ``lost_timeout_frames`` → SEARCH.

Invalid event/state pairs are rejected: ``accepted=False``, no counter or
state change. Paper replacement is valid only in TRACK. Recovery is valid
only in LOST.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Optional

from ar_wordsearch.tracking.models import (
    TrackingState,
    ValidationDecision,
    ValidationResult,
)


@dataclass(frozen=True)
class TrackingStateMachineConfig:
    """Named thresholds for the tracking FSM.

    Defaults match the Task 1 spec where it names a value; the rest are
    documented lock / retry / miss policies.
    """

    lock_confirmations: int = 3
    lock_miss_limit: int = 5
    corner_motion_threshold_px: float = 8.0
    read_retry_limit: int = 2
    lost_timeout_frames: int = 15

    def __post_init__(self) -> None:
        if self.lock_confirmations < 1:
            raise ValueError("lock_confirmations must be >= 1")
        if self.lock_miss_limit < 1:
            raise ValueError("lock_miss_limit must be >= 1")
        if self.corner_motion_threshold_px < 0:
            raise ValueError("corner_motion_threshold_px must be >= 0")
        if self.read_retry_limit < 0:
            raise ValueError("read_retry_limit must be >= 0")
        if self.lost_timeout_frames < 1:
            raise ValueError("lost_timeout_frames must be >= 1")


@dataclass(frozen=True)
class GridObservation:
    """Image-free grid observation for SEARCH and LOCK.

    ``corner_motion_px`` is optional. ``None`` skips the LOCK motion check.
    """

    valid: bool
    rows: int = 0
    cols: int = 0
    corner_motion_px: Optional[float] = None

    @property
    def has_valid_grid(self) -> bool:
        return self.valid and self.rows > 0 and self.cols > 0


@dataclass(frozen=True)
class ReadOutcome:
    """Caller-reported recognition result. The FSM does not read letters."""

    success: bool
    reason: str = ""


@dataclass(frozen=True)
class PaperReplacement:
    """Caller-detected paper/grid swap while in TRACK."""

    rows: int = 0
    cols: int = 0

    @property
    def has_valid_grid(self) -> bool:
        return self.rows > 0 and self.cols > 0


@dataclass(frozen=True)
class RecoveryObservation:
    """Caller-reported recovery information while in LOST.

    ``same_paper``:
        True  — identity matches the paper that was lost.
        False — a different paper/grid was detected.
        None  — no identity decision this frame.
    """

    same_paper: Optional[bool] = None
    tracking_valid: bool = False
    rows: int = 0
    cols: int = 0

    @property
    def has_valid_grid(self) -> bool:
        return self.rows > 0 and self.cols > 0


@dataclass(frozen=True)
class TransitionResult:
    """Result of one event. No callbacks or hidden side effects."""

    previous_state: TrackingState
    state: TrackingState
    accepted: bool
    reason: str

    @property
    def transitioned(self) -> bool:
        return self.accepted and self.state is not self.previous_state


class TrackingStateMachine:
    """Deterministic SEARCH → LOCK → READ → TRACK / LOST controller."""

    def __init__(
        self,
        config: Optional[TrackingStateMachineConfig] = None,
        **overrides: object,
    ) -> None:
        base = config or TrackingStateMachineConfig()
        if overrides:
            allowed = {item.name for item in fields(TrackingStateMachineConfig)}
            unknown = set(overrides) - allowed
            if unknown:
                raise TypeError(f"Unknown config fields: {sorted(unknown)}")
            self._config = TrackingStateMachineConfig(**{**asdict(base), **overrides})
        else:
            self._config = base
        self._state = TrackingState.SEARCH
        self._expected_rows: Optional[int] = None
        self._expected_cols: Optional[int] = None
        self._confirmation_count = 0
        self._lock_miss_count = 0
        self._read_fail_count = 0
        self._lost_frame_count = 0

    @property
    def config(self) -> TrackingStateMachineConfig:
        return self._config

    @property
    def state(self) -> TrackingState:
        return self._state

    @property
    def confirmation_count(self) -> int:
        return self._confirmation_count

    @property
    def lock_miss_count(self) -> int:
        return self._lock_miss_count

    @property
    def read_fail_count(self) -> int:
        return self._read_fail_count

    @property
    def lost_frame_count(self) -> int:
        return self._lost_frame_count

    @property
    def expected_rows(self) -> Optional[int]:
        return self._expected_rows

    @property
    def expected_cols(self) -> Optional[int]:
        return self._expected_cols

    def on_search_result(self, observation: GridObservation) -> TransitionResult:
        previous = self._state
        if previous is not TrackingState.SEARCH:
            return self._reject(previous, "search result is only valid in SEARCH")
        if not observation.has_valid_grid:
            return self._stay(previous, "no valid grid; remaining in SEARCH")
        self._enter_lock(observation.rows, observation.cols)
        return self._accept(previous, "valid grid found; entering LOCK")

    def on_lock_confirmation(self, observation: GridObservation) -> TransitionResult:
        previous = self._state
        if previous is not TrackingState.LOCK:
            return self._reject(previous, "lock confirmation is only valid in LOCK")
        if not observation.has_valid_grid:
            return self._lock_missing_detection(previous)
        if not self._dimensions_match(observation.rows, observation.cols):
            return self._lock_dimension_change(previous, observation)
        if not self._motion_within_threshold(observation.corner_motion_px):
            return self._lock_motion_exceeded(previous)
        return self._lock_good_confirmation(previous, observation)

    def on_read_result(self, outcome: ReadOutcome) -> TransitionResult:
        previous = self._state
        if previous is not TrackingState.READ:
            return self._reject(previous, "read result is only valid in READ")
        if outcome.success:
            self._enter_track()
            return self._accept(previous, "read succeeded; entering TRACK")
        return self._read_failed(previous, outcome)

    def on_track_validation(self, result: ValidationResult) -> TransitionResult:
        previous = self._state
        if previous is not TrackingState.TRACK:
            return self._reject(previous, "track validation is only valid in TRACK")
        if result.decision is ValidationDecision.FAIL:
            self._enter_lost()
            return self._accept(previous, "tracking failed; entering LOST")
        if result.decision is ValidationDecision.HOLD:
            return self._stay(previous, "tracking held; remaining in TRACK")
        return self._stay(previous, "tracking valid; remaining in TRACK")

    def on_paper_replaced(self, event: PaperReplacement) -> TransitionResult:
        previous = self._state
        if previous is not TrackingState.TRACK:
            return self._reject(previous, "paper replacement is only valid in TRACK")
        rows = event.rows if event.has_valid_grid else (self._expected_rows or 0)
        cols = event.cols if event.has_valid_grid else (self._expected_cols or 0)
        self._enter_lock(rows, cols)
        return self._accept(previous, "paper replaced; entering LOCK")

    def on_lost_recovery(self, observation: RecoveryObservation) -> TransitionResult:
        previous = self._state
        if previous is not TrackingState.LOST:
            return self._reject(previous, "lost recovery is only valid in LOST")
        if observation.same_paper is False and observation.has_valid_grid:
            self._enter_lock(observation.rows, observation.cols)
            return self._accept(previous, "different paper detected; entering LOCK")
        if observation.same_paper is True and observation.tracking_valid:
            self._enter_track()
            return self._accept(previous, "same paper recovered; entering TRACK")
        return self._lost_timeout_tick(previous)

    def _lock_missing_detection(self, previous: TrackingState) -> TransitionResult:
        self._confirmation_count = 0
        self._lock_miss_count += 1
        if self._lock_miss_count >= self._config.lock_miss_limit:
            self._enter_search()
            return self._accept(
                previous,
                "lock miss limit reached; returning to SEARCH",
            )
        return self._stay(previous, "invalid/missing detection; confirmation reset")

    def _lock_dimension_change(
        self,
        previous: TrackingState,
        observation: GridObservation,
    ) -> TransitionResult:
        self._confirmation_count = 0
        self._lock_miss_count = 0
        self._expected_rows = observation.rows
        self._expected_cols = observation.cols
        return self._stay(previous, "grid dimensions changed; confirmation reset")

    def _lock_motion_exceeded(self, previous: TrackingState) -> TransitionResult:
        self._confirmation_count = 0
        return self._stay(previous, "corner motion exceeds threshold; confirmation reset")

    def _lock_good_confirmation(
        self,
        previous: TrackingState,
        observation: GridObservation,
    ) -> TransitionResult:
        if self._expected_rows is None or self._expected_cols is None:
            self._expected_rows = observation.rows
            self._expected_cols = observation.cols
        self._lock_miss_count = 0
        self._confirmation_count += 1
        if self._confirmation_count >= self._config.lock_confirmations:
            self._enter_read()
            return self._accept(previous, "lock confirmed; entering READ")
        return self._stay(previous, "lock confirmation accepted")

    def _read_failed(self, previous: TrackingState, outcome: ReadOutcome) -> TransitionResult:
        self._read_fail_count += 1
        detail = outcome.reason or "read unsuccessful"
        if self._read_fail_count >= self._config.read_retry_limit:
            self._enter_lock(self._expected_rows or 0, self._expected_cols or 0)
            return self._accept(
                previous,
                f"{detail}; retry limit reached, returning to LOCK",
            )
        return self._stay(previous, f"{detail}; remaining in READ to retry")

    def _lost_timeout_tick(self, previous: TrackingState) -> TransitionResult:
        self._lost_frame_count += 1
        if self._lost_frame_count >= self._config.lost_timeout_frames:
            self._enter_search()
            return self._accept(previous, "lost timeout reached; returning to SEARCH")
        return self._stay(previous, "no recovery this frame; remaining in LOST")

    def _dimensions_match(self, rows: int, cols: int) -> bool:
        if self._expected_rows is None or self._expected_cols is None:
            return True
        return rows == self._expected_rows and cols == self._expected_cols

    def _motion_within_threshold(self, corner_motion_px: Optional[float]) -> bool:
        if corner_motion_px is None:
            return True
        return corner_motion_px <= self._config.corner_motion_threshold_px

    def _enter_search(self) -> None:
        self._state = TrackingState.SEARCH
        self._expected_rows = None
        self._expected_cols = None
        self._confirmation_count = 0
        self._lock_miss_count = 0
        self._read_fail_count = 0
        self._lost_frame_count = 0

    def _enter_lock(self, rows: int, cols: int) -> None:
        self._state = TrackingState.LOCK
        self._expected_rows = rows if rows > 0 else None
        self._expected_cols = cols if cols > 0 else None
        self._confirmation_count = 0
        self._lock_miss_count = 0
        self._read_fail_count = 0
        self._lost_frame_count = 0

    def _enter_read(self) -> None:
        self._state = TrackingState.READ
        self._confirmation_count = 0
        self._lock_miss_count = 0
        self._read_fail_count = 0
        self._lost_frame_count = 0

    def _enter_track(self) -> None:
        self._state = TrackingState.TRACK
        self._confirmation_count = 0
        self._lock_miss_count = 0
        self._read_fail_count = 0
        self._lost_frame_count = 0

    def _enter_lost(self) -> None:
        self._state = TrackingState.LOST
        self._confirmation_count = 0
        self._lock_miss_count = 0
        self._read_fail_count = 0
        self._lost_frame_count = 0

    def _reject(self, previous: TrackingState, reason: str) -> TransitionResult:
        return TransitionResult(
            previous_state=previous,
            state=self._state,
            accepted=False,
            reason=reason,
        )

    def _accept(self, previous: TrackingState, reason: str) -> TransitionResult:
        return TransitionResult(
            previous_state=previous,
            state=self._state,
            accepted=True,
            reason=reason,
        )

    def _stay(self, previous: TrackingState, reason: str) -> TransitionResult:
        return self._accept(previous, reason)
