"""Task 6: paper identity from grid size and T3 letter content.

Compares a locked puzzle fingerprint to a new full-detection observation.
Does **not** run detection, recognition, optical flow, motion estimation,
or tracking validation. Does not emit FSM events from ``evaluate``.

Identity evidence is limited to:

- Grid dimensions
- T3 upright letter matrices
- T3 declared orientation ``(k, mirrored)``
- Existing blank information on ``CellReading``

Motion, homography, corner displacement, optical-flow quality, tracking
confidence, and pose similarity are not identity evidence.

Score A / Score B
-----------------
Score A is the Hamming distance between the two **upright** letter
matrices at matching indices. It is the only score that may produce SAME.

Score B is the Hamming distance after mapping the new matrix through the
declared orientations with T3 ``transform`` / ``inverse_transform``:

    inverse_transform(transform(M_new, k_new, m_new), k_lock, m_lock)

Score B is diagnostic. It never independently produces SAME, and
``min(Score A, Score B)`` is not used.

Decision table (after size policy and comparable-cell / blank gates)
-------------------------------------------------------------------
- Score A defined and strictly below ``same_threshold`` → SAME.
- Score A high, Score B low, declared orientations differ → UNCERTAIN
  (T3 re-pick on the same warp vs rotate/mirror-equivalent other puzzle;
  the allowed inputs cannot distinguish them).
- Score A high and Score B high or undefined → apply DIFFERENT
  thresholds to Score A (0.60, or 0.70 in TRACK with validation OK).
- Score A high on a low-confidence (motion-blurred) read → UNCERTAIN.
- Score A unavailable → UNCERTAIN, unless a valid non-transpose size
  mismatch independently establishes DIFFERENT.

This classifier compares available puzzle content. It does not claim
physical paper identity is guaranteed.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from enum import Enum
from typing import Optional, Tuple

import numpy as np

from ar_wordsearch.grid.detection import GridResult
from ar_wordsearch.recognition.letter_reader import RecognitionResult
from ar_wordsearch.recognition.templates import LETTERS, inverse_transform, transform
from ar_wordsearch.tracking.models import (
    TrackingState,
    ValidationDecision,
    ValidationResult,
)
from ar_wordsearch.tracking.state_machine import (
    PaperReplacement,
    RecoveryObservation,
    TrackingStateMachine,
    TransitionResult,
)
from ar_wordsearch.tracking.voting import TemporalVoter

_UNAVAILABLE = None


class IdentityLabel(str, Enum):
    SAME = "same"
    DIFFERENT = "different"
    UNCERTAIN = "uncertain"


@dataclass(frozen=True)
class PaperIdentityConfig:
    """Named thresholds for paper identity.

    Numerical defaults are starting values from the approved Task 6 design.
    They are **not** named in the project specification.
    """

    # SAME is allowed only when Score A is strictly below this value.
    same_threshold: float = 0.15
    # DIFFERENT bar for Score A in LOST and in TRACK without validation OK.
    # Another puzzle disagrees on about 96% of the letters (1 in 26 agrees by
    # chance). Blurred camera reads of the same paper disagreed on up to 54%.
    different_threshold: float = 0.60
    # Stricter DIFFERENT bar while TRACK and Task 4 reports OK.
    track_ok_different_threshold: float = 0.70
    # Floor on comparable A–Z cells before Hamming is trusted.
    min_comparable_cells: int = 8
    min_comparable_fraction: float = 0.25
    # Native blank fraction on the new recognition that vetoes DIFFERENT.
    blank_fraction_veto: float = 0.20
    # A motion-blurred view of the same paper is read as random letters. Its
    # median confidence was 0.80 on camera, against 0.94 and more for sharp
    # reads, so below this value a read cannot call the paper different.
    min_different_confidence: float = 0.85

    def __post_init__(self) -> None:
        if not (0.0 <= self.same_threshold <= 1.0):
            raise ValueError("same_threshold must be in [0, 1]")
        if not (0.0 <= self.different_threshold <= 1.0):
            raise ValueError("different_threshold must be in [0, 1]")
        if not (0.0 <= self.track_ok_different_threshold <= 1.0):
            raise ValueError("track_ok_different_threshold must be in [0, 1]")
        if self.same_threshold > self.different_threshold:
            raise ValueError("same_threshold must be <= different_threshold")
        if self.different_threshold > self.track_ok_different_threshold:
            raise ValueError(
                "different_threshold must be <= track_ok_different_threshold"
            )
        if self.min_comparable_cells < 1:
            raise ValueError("min_comparable_cells must be >= 1")
        if not (0.0 <= self.min_comparable_fraction <= 1.0):
            raise ValueError("min_comparable_fraction must be in [0, 1]")
        if not (0.0 <= self.blank_fraction_veto <= 1.0):
            raise ValueError("blank_fraction_veto must be in [0, 1]")
        if not (0.0 <= self.min_different_confidence <= 1.0):
            raise ValueError("min_different_confidence must be in [0, 1]")


@dataclass(frozen=True)
class IdentityObservation:
    """One identity check against the locked fingerprint.

    ``grid`` is a full detection only. A tracked ``MotionResult.grid`` is
    not a fresh size observation and must not be supplied here.
    """

    state: TrackingState
    recognition: Optional[RecognitionResult] = None
    validation: Optional[ValidationResult] = None
    grid: Optional[GridResult] = None
    tracking_valid: bool = False


@dataclass(frozen=True)
class IdentityDecision:
    """Result of one identity comparison. Missing scores are ``None``."""

    label: IdentityLabel
    reason: str
    score_a: Optional[float] = None
    score_b: Optional[float] = None
    comparable_cells: int = 0
    blank_fraction: Optional[float] = None
    rows: int = 0
    cols: int = 0
    tracking_valid: bool = False


@dataclass(frozen=True)
class _ParsedRecognition:
    rows: int
    cols: int
    k: int
    mirrored: bool
    letters: np.ndarray
    blanks: np.ndarray
    confidence: float  # median over the cells that hold a letter


class PaperIdentity:
    """Locked size / upright-letter / orientation fingerprint."""

    def __init__(
        self,
        config: Optional[PaperIdentityConfig] = None,
        **overrides: object,
    ) -> None:
        base = config or PaperIdentityConfig()
        if overrides:
            allowed = {item.name for item in fields(PaperIdentityConfig)}
            unknown = set(overrides) - allowed
            if unknown:
                raise TypeError(f"Unknown config fields: {sorted(unknown)}")
            self._config = PaperIdentityConfig(**{**asdict(base), **overrides})
        else:
            self._config = base
        self._rows: Optional[int] = None
        self._cols: Optional[int] = None
        self._matrix: Optional[np.ndarray] = None
        self._orientation: Optional[Tuple[int, bool]] = None

    @property
    def config(self) -> PaperIdentityConfig:
        return self._config

    @property
    def rows(self) -> Optional[int]:
        return self._rows

    @property
    def cols(self) -> Optional[int]:
        return self._cols

    @property
    def orientation(self) -> Optional[Tuple[int, bool]]:
        """Locked ``(k, mirrored)`` used when computing Score B."""
        return self._orientation

    def lock(
        self,
        rows: int,
        cols: int,
        matrix: Optional[np.ndarray] = None,
        orientation: Optional[Tuple[int, bool]] = None,
    ) -> None:
        """Store a fingerprint. ``matrix`` is copied; it is not mutated later."""
        rows = int(rows)
        cols = int(cols)
        if rows <= 0 or cols <= 0:
            raise ValueError("rows and cols must be > 0")
        stored: Optional[np.ndarray] = None
        if matrix is not None:
            stored = np.array(matrix, dtype="<U1", copy=True)
            if stored.ndim != 2 or stored.shape != (rows, cols):
                raise ValueError(
                    f"matrix shape {getattr(stored, 'shape', None)} "
                    f"does not match ({rows}, {cols})"
                )
        stored_orientation: Optional[Tuple[int, bool]] = None
        if orientation is not None:
            stored_orientation = (int(orientation[0]), bool(orientation[1]))
        self._rows = rows
        self._cols = cols
        self._matrix = stored
        self._orientation = stored_orientation

    def lock_from_voter(self, voter: TemporalVoter) -> None:
        """Copy the voter's stable matrix and locked orientation."""
        if not isinstance(voter, TemporalVoter):
            raise TypeError("voter must be a TemporalVoter")
        snapshot = voter.snapshot()
        matrix = snapshot.matrix
        if matrix.ndim != 2 or matrix.size == 0:
            self.clear()
            return
        rows, cols = int(matrix.shape[0]), int(matrix.shape[1])
        self.lock(rows, cols, matrix, voter.orientation)

    def clear(self) -> None:
        """Drop the locked fingerprint."""
        self._rows = None
        self._cols = None
        self._matrix = None
        self._orientation = None

    def evaluate(self, observation: IdentityObservation) -> IdentityDecision:
        """Classify one observation. Does not mutate this fingerprint or the FSM."""
        if not isinstance(observation, IdentityObservation):
            raise TypeError("observation must be an IdentityObservation")

        tracking_valid = bool(observation.tracking_valid)
        parsed, parse_status = _parse_recognition(observation.recognition)

        if observation.recognition is not None and parse_status == "malformed":
            return _decision(
                IdentityLabel.UNCERTAIN,
                "malformed recognition",
                tracking_valid=tracking_valid,
            )

        new_rows, new_cols = _observation_size(observation, parsed, parse_status)
        if parse_status == "invalid_size" and observation.recognition is not None:
            return _decision(
                IdentityLabel.UNCERTAIN,
                "invalid or missing dimensions",
                blank_fraction=_blank_fraction(parsed),
                tracking_valid=tracking_valid,
            )

        if self._rows is None or self._cols is None:
            return _decision(
                IdentityLabel.UNCERTAIN,
                "no locked fingerprint",
                blank_fraction=_blank_fraction(parsed),
                rows=new_rows,
                cols=new_cols,
                tracking_valid=tracking_valid,
            )

        if new_rows <= 0 or new_cols <= 0:
            return _decision(
                IdentityLabel.UNCERTAIN,
                "invalid or missing dimensions",
                blank_fraction=_blank_fraction(parsed),
                tracking_valid=tracking_valid,
            )

        size_kind = _size_relation(self._rows, self._cols, new_rows, new_cols)
        if size_kind == "mismatch":
            return _decision(
                IdentityLabel.DIFFERENT,
                "grid size mismatch",
                blank_fraction=_blank_fraction(parsed),
                rows=new_rows,
                cols=new_cols,
                tracking_valid=tracking_valid,
            )

        return self._classify_letters(
            observation,
            parsed,
            new_rows,
            new_cols,
            tracking_valid,
        )

    def _classify_letters(
        self,
        observation: IdentityObservation,
        parsed: Optional[_ParsedRecognition],
        new_rows: int,
        new_cols: int,
        tracking_valid: bool,
    ) -> IdentityDecision:
        blank_fraction = _blank_fraction(parsed)
        if parsed is None or self._matrix is None:
            return _decision(
                IdentityLabel.UNCERTAIN,
                "insufficient letter evidence",
                blank_fraction=blank_fraction,
                rows=new_rows,
                cols=new_cols,
                tracking_valid=tracking_valid,
            )

        score_a, comparable_a = _hamming_upright(self._matrix, parsed)
        score_b, _comparable_b = _hamming_orientation_normalized(
            self._matrix,
            self._orientation,
            parsed,
        )

        if score_a is None:
            return _decision(
                IdentityLabel.UNCERTAIN,
                "score A unavailable",
                score_a=score_a,
                score_b=score_b,
                comparable_cells=comparable_a,
                blank_fraction=blank_fraction,
                rows=new_rows,
                cols=new_cols,
                tracking_valid=tracking_valid,
            )

        total_cells = int(self._matrix.size)
        min_comparable = max(
            self._config.min_comparable_cells,
            self._config.min_comparable_fraction * total_cells,
        )
        if comparable_a < min_comparable:
            return _decision(
                IdentityLabel.UNCERTAIN,
                "insufficient comparable cells",
                score_a=score_a,
                score_b=score_b,
                comparable_cells=comparable_a,
                blank_fraction=blank_fraction,
                rows=new_rows,
                cols=new_cols,
                tracking_valid=tracking_valid,
            )

        if score_a < self._config.same_threshold:
            return _decision(
                IdentityLabel.SAME,
                "same paper (score A)",
                score_a=score_a,
                score_b=score_b,
                comparable_cells=comparable_a,
                blank_fraction=blank_fraction,
                rows=new_rows,
                cols=new_cols,
                tracking_valid=tracking_valid,
            )

        new_orientation = (parsed.k, parsed.mirrored)
        orientations_differ = (
            self._orientation is not None and new_orientation != self._orientation
        )
        if (
            orientations_differ
            and score_b is not None
            and score_b < self._config.same_threshold
        ):
            return _decision(
                IdentityLabel.UNCERTAIN,
                "ambiguous orientation: score A high and score B low",
                score_a=score_a,
                score_b=score_b,
                comparable_cells=comparable_a,
                blank_fraction=blank_fraction,
                rows=new_rows,
                cols=new_cols,
                tracking_valid=tracking_valid,
            )

        different_bar = self._different_threshold(observation)
        if score_a >= different_bar:
            if (
                blank_fraction is not None
                and blank_fraction >= self._config.blank_fraction_veto
            ):
                return _decision(
                    IdentityLabel.UNCERTAIN,
                    "blank-fraction veto",
                    score_a=score_a,
                    score_b=score_b,
                    comparable_cells=comparable_a,
                    blank_fraction=blank_fraction,
                    rows=new_rows,
                    cols=new_cols,
                    tracking_valid=tracking_valid,
                )
            if parsed.confidence < self._config.min_different_confidence:
                return _decision(
                    IdentityLabel.UNCERTAIN,
                    "low-confidence read",
                    score_a=score_a,
                    score_b=score_b,
                    comparable_cells=comparable_a,
                    blank_fraction=blank_fraction,
                    rows=new_rows,
                    cols=new_cols,
                    tracking_valid=tracking_valid,
                )
            return _decision(
                IdentityLabel.DIFFERENT,
                "different paper (score A)",
                score_a=score_a,
                score_b=score_b,
                comparable_cells=comparable_a,
                blank_fraction=blank_fraction,
                rows=new_rows,
                cols=new_cols,
                tracking_valid=tracking_valid,
            )

        return _decision(
            IdentityLabel.UNCERTAIN,
            "hamming in gray zone",
            score_a=score_a,
            score_b=score_b,
            comparable_cells=comparable_a,
            blank_fraction=blank_fraction,
            rows=new_rows,
            cols=new_cols,
            tracking_valid=tracking_valid,
        )

    def _different_threshold(self, observation: IdentityObservation) -> float:
        if observation.state is TrackingState.TRACK and observation.validation is not None:
            if observation.validation.decision is ValidationDecision.OK:
                return self._config.track_ok_different_threshold
        return self._config.different_threshold


def apply_identity_decision(
    decision: IdentityDecision,
    fsm: TrackingStateMachine,
    voter: TemporalVoter,
    identity: PaperIdentity,
) -> Optional[TransitionResult]:
    """Dispatch the existing FSM identity events and reset the voter on DIFFERENT.

    TRACK SAME / UNCERTAIN emit nothing (``on_track_validation`` stays with
    the tracker). LOST UNCERTAIN uses ``same_paper=None`` so the existing
    timeout still runs. The voter is reset only after an **accepted**
    DIFFERENT transition.
    """
    if not isinstance(decision, IdentityDecision):
        raise TypeError("decision must be an IdentityDecision")
    if not isinstance(fsm, TrackingStateMachine):
        raise TypeError("fsm must be a TrackingStateMachine")
    if not isinstance(voter, TemporalVoter):
        raise TypeError("voter must be a TemporalVoter")
    if not isinstance(identity, PaperIdentity):
        raise TypeError("identity must be a PaperIdentity")

    state = fsm.state
    if state is TrackingState.TRACK:
        if decision.label is IdentityLabel.DIFFERENT:
            result = fsm.on_paper_replaced(
                PaperReplacement(rows=decision.rows, cols=decision.cols)
            )
            if result.accepted:
                voter.reset()
                identity.clear()
            return result
        return None

    if state is TrackingState.LOST:
        if (
            decision.label is IdentityLabel.DIFFERENT
            and decision.rows > 0
            and decision.cols > 0
        ):
            result = fsm.on_lost_recovery(
                RecoveryObservation(
                    same_paper=False,
                    tracking_valid=False,
                    rows=decision.rows,
                    cols=decision.cols,
                )
            )
            if result.accepted:
                voter.reset()
                identity.clear()
            return result
        if decision.label is IdentityLabel.SAME:
            return fsm.on_lost_recovery(
                RecoveryObservation(
                    same_paper=True,
                    tracking_valid=decision.tracking_valid,
                    rows=decision.rows,
                    cols=decision.cols,
                )
            )
        return fsm.on_lost_recovery(
            RecoveryObservation(
                same_paper=None,
                tracking_valid=False,
                rows=decision.rows,
                cols=decision.cols,
            )
        )

    return None


def _decision(
    label: IdentityLabel,
    reason: str,
    *,
    score_a: Optional[float] = _UNAVAILABLE,
    score_b: Optional[float] = _UNAVAILABLE,
    comparable_cells: int = 0,
    blank_fraction: Optional[float] = None,
    rows: int = 0,
    cols: int = 0,
    tracking_valid: bool = False,
) -> IdentityDecision:
    return IdentityDecision(
        label=label,
        reason=reason,
        score_a=score_a,
        score_b=score_b,
        comparable_cells=comparable_cells,
        blank_fraction=blank_fraction,
        rows=rows,
        cols=cols,
        tracking_valid=tracking_valid,
    )


def _parse_recognition(
    recognition: Optional[RecognitionResult],
) -> Tuple[Optional[_ParsedRecognition], str]:
    if recognition is None:
        return None, "missing"
    if not isinstance(recognition, RecognitionResult):
        return None, "malformed"
    try:
        rows = int(recognition.rows)
        cols = int(recognition.cols)
        k = int(recognition.k)
        mirrored = bool(recognition.mirrored)
    except (TypeError, ValueError):
        return None, "malformed"
    if rows <= 0 or cols <= 0:
        return None, "invalid_size"
    readings = recognition.readings
    if not isinstance(readings, list) or len(readings) != rows:
        return None, "malformed"
    letters = np.empty((rows, cols), dtype="<U1")
    blanks = np.zeros((rows, cols), dtype=bool)
    confidences = np.zeros((rows, cols), dtype=float)
    for r in range(rows):
        row = readings[r]
        if not isinstance(row, list) or len(row) != cols:
            return None, "malformed"
        for c in range(cols):
            cell = row[c]
            if cell is None:
                return None, "malformed"
            try:
                letters[r, c] = str(cell.letter)
                blanks[r, c] = bool(cell.blank)
                confidences[r, c] = float(cell.confidence)
            except (AttributeError, TypeError, ValueError):
                return None, "malformed"
    return (
        _ParsedRecognition(
            rows=rows,
            cols=cols,
            k=k,
            mirrored=mirrored,
            letters=letters,
            blanks=blanks,
            confidence=0.0 if blanks.all() else float(np.median(confidences[~blanks])),
        ),
        "ok",
    )


def _observation_size(
    observation: IdentityObservation,
    parsed: Optional[_ParsedRecognition],
    parse_status: str,
) -> Tuple[int, int]:
    if parse_status == "ok" and parsed is not None:
        return parsed.rows, parsed.cols
    grid = observation.grid
    if grid is None:
        return 0, 0
    try:
        rows = int(grid.rows)
        cols = int(grid.cols)
    except (TypeError, ValueError, AttributeError):
        return 0, 0
    return rows, cols


def _size_relation(lock_r: int, lock_c: int, new_r: int, new_c: int) -> str:
    if new_r == lock_r and new_c == lock_c:
        return "same"
    if lock_r != lock_c and new_r == lock_c and new_c == lock_r:
        return "transpose"
    return "mismatch"


def _blank_fraction(parsed: Optional[_ParsedRecognition]) -> Optional[float]:
    if parsed is None or parsed.blanks.size == 0:
        return None
    return float(parsed.blanks.mean())


def _hamming(
    locked: np.ndarray,
    new_letters: np.ndarray,
    new_blanks: np.ndarray,
) -> Tuple[Optional[float], int]:
    if locked.shape != new_letters.shape or locked.shape != new_blanks.shape:
        return None, 0
    letter_values = list(LETTERS)
    locked_ok = np.isin(locked, letter_values)
    new_ok = np.isin(new_letters, letter_values)
    comparable = locked_ok & new_ok & np.logical_not(new_blanks)
    n = int(comparable.sum())
    if n == 0:
        return None, 0
    disagreements = comparable & (locked != new_letters)
    score = float(disagreements.sum()) / float(n)
    if not np.isfinite(score):
        return None, n
    return score, n


def _hamming_upright(
    locked: np.ndarray,
    parsed: _ParsedRecognition,
) -> Tuple[Optional[float], int]:
    return _hamming(locked, parsed.letters, parsed.blanks)


def _hamming_orientation_normalized(
    locked: np.ndarray,
    locked_orientation: Optional[Tuple[int, bool]],
    parsed: _ParsedRecognition,
) -> Tuple[Optional[float], int]:
    if locked_orientation is None:
        return None, 0
    k_lock, m_lock = locked_orientation
    aligned_letters = inverse_transform(
        transform(parsed.letters, parsed.k, parsed.mirrored),
        k_lock,
        m_lock,
    )
    aligned_blanks = inverse_transform(
        transform(parsed.blanks, parsed.k, parsed.mirrored),
        k_lock,
        m_lock,
    )
    if aligned_blanks.dtype != bool:
        aligned_blanks = aligned_blanks.astype(bool)
    return _hamming(locked, aligned_letters, aligned_blanks)
