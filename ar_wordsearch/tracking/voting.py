"""Task 5: confidence-weighted temporal voting over trusted recognition frames.

Combines successive T3 ``RecognitionResult`` observations into a stable
per-cell letter matrix. Does **not** run recognition, search, optical flow,
motion estimation, or tracking validation.

Trusted-frame gating
--------------------
Only ``ValidationResult.decision == ValidationDecision.OK`` may add evidence
or update stable letters. ``HOLD`` and ``FAIL`` return the current snapshot
unchanged. ``motion.grid is not None`` is never consulted; Task 4's decision
is the authority.

Duplicate-frame protection
--------------------------
The caller must supply an explicit ``frame_id`` (typically the live-loop
frame index). Wall-clock time and internally generated identifiers are not
used. A ``frame_id`` already ingested since the last ``reset()`` is ignored:
it does not add evidence, does not update stable letters, and does not
increment ``n_frames``. ``HOLD`` / ``FAIL`` / rejected frames do not consume
the id, so a later ``OK`` with the same id can still vote.

Atomic ingest
-------------
Every cell reading is validated and copied into local storage **before**
orientation, dimensions, histories, stable letters, frame ids, frame
count, or ``changed_cells`` change. A malformed cell (``None`` or an
object missing ``CellReading`` attributes) rejects the **whole** frame
with no state mutation. The same ``frame_id`` may then be retried.

Confidence
----------
T3 ``CellReading.confidence`` is a normalized-cross-correlation score
on the ``[0, 1]`` quality scale used by letter-reader evaluation
(NCC of unit-norm glyphs is at most 1; feature penalties only decrease
the score). Non-finite values, scores below ``min_confidence``, and
scores above 1 are ignored as no evidence for that cell — the same
policy as a blank or unknown letter. The rest of a valid frame is still
eligible.

Change events
-------------
``ingest`` returns the cells whose stable letter changed **on that
call**. HOLD, FAIL, duplicate, and incompatible frames therefore
return empty ``changed_cells`` and store that empty event on
``voter.changed_cells``, so a previous OK change is not attributed to
the later frame. ``snapshot()`` is a non-mutating view: ``changed`` is
always False and ``changed_cells`` is always empty. Malformed input is
not a processed call: it returns a no-change snapshot without updating
``voter.changed_cells``.

Orientation
-----------
The first accepted ``OK`` result locks ``(k, mirrored)`` from T3
(``RecognitionResult.k``, ``RecognitionResult.mirrored``). Later evidence
with a different pair is rejected rather than rotated, mirrored, or mixed.
Grid ``(rows, cols)`` is locked the same way.

Stable output is a ``VoteSnapshot``. Unstable cells are ``"?"`` until enough
weighted evidence exists. This module does not rebuild a ``RecognitionResult``
or call ``search_words``.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import asdict, dataclass, fields
from typing import Dict, Hashable, List, Optional, Tuple

import numpy as np

from ar_wordsearch.recognition.letter_reader import RecognitionResult
from ar_wordsearch.recognition.templates import LETTERS
from ar_wordsearch.tracking.models import (
    ValidationDecision,
    ValidationResult,
    VoteSnapshot,
)

_LETTERS = frozenset(LETTERS)
_UNSTABLE = "?"


@dataclass(frozen=True)
class TemporalVoterConfig:
    """Named thresholds for per-cell temporal voting.

    Numerical defaults are starting values for a deterministic, conservative
    policy. They are **not** named in the project specification.
    """

    # Last-W accepted observations per cell. Spec requires voting "across
    # several frames"; 5 is one short window (~0.3 s at 15 FPS) and matches
    # the approved T4 roadmap starting W.
    window_size: int = 5
    # Drop near-zero, non-finite, or out-of-range T3 NCC scores. Real cell
    # scores on a locked read are typically ~0.7–0.97, so 0.20 is a noise
    # floor, not a quality gate. Destabilization is prevented by
    # ``min_change_share``. T3 evaluation treats confidence as ``[0, 1]``.
    min_confidence: float = 0.20
    # One frame is not temporal. Two accepted observations are the minimum
    # that can corroborate a letter before it becomes stable.
    min_observations: int = 2
    # Establishing a letter requires at least half of the window's weighted
    # evidence. A 3-way split cannot lock a cell.
    min_winner_share: float = 0.50
    # Hysteresis: changing an established letter needs a stricter majority
    # than first establishing one, so a brief disagreement does not flip.
    min_change_share: float = 0.60

    def __post_init__(self) -> None:
        if self.window_size < 1:
            raise ValueError("window_size must be >= 1")
        if not (0.0 <= self.min_confidence <= 1.0):
            raise ValueError("min_confidence must be in [0, 1]")
        if self.min_observations < 1:
            raise ValueError("min_observations must be >= 1")
        if self.min_observations > self.window_size:
            raise ValueError("min_observations must be <= window_size")
        if not (0.0 <= self.min_winner_share <= 1.0):
            raise ValueError("min_winner_share must be in [0, 1]")
        if not (0.0 <= self.min_change_share <= 1.0):
            raise ValueError("min_change_share must be in [0, 1]")


@dataclass(frozen=True)
class _Observation:
    letter: str
    confidence: float


class TemporalVoter:
    """Bounded, confidence-weighted vote per grid cell."""

    def __init__(
        self,
        config: Optional[TemporalVoterConfig] = None,
        **overrides: object,
    ) -> None:
        base = config or TemporalVoterConfig()
        if overrides:
            allowed = {item.name for item in fields(TemporalVoterConfig)}
            unknown = set(overrides) - allowed
            if unknown:
                raise TypeError(f"Unknown config fields: {sorted(unknown)}")
            self._config = TemporalVoterConfig(**{**asdict(base), **overrides})
        else:
            self._config = base
        self._histories: Dict[Tuple[int, int], deque] = defaultdict(
            lambda: deque(maxlen=self._config.window_size)
        )
        self._stable: Dict[Tuple[int, int], str] = {}
        self._support: Dict[Tuple[int, int], float] = {}
        self._ingested_ids: set = set()
        self._orientation: Optional[Tuple[int, bool]] = None
        self._rows: Optional[int] = None
        self._cols: Optional[int] = None
        self._n_frames: int = 0
        self._changed_cells: Tuple[Tuple[int, int], ...] = ()

    @property
    def config(self) -> TemporalVoterConfig:
        return self._config

    @property
    def orientation(self) -> Optional[Tuple[int, bool]]:
        """Locked ``(k, mirrored)`` from the first accepted T3 result."""
        return self._orientation

    @property
    def changed_cells(self) -> Tuple[Tuple[int, int], ...]:
        """Cells whose stable letter changed on the last processed ``ingest``.

        Matches the last ``ingest`` return for HOLD, FAIL, duplicate,
        incompatible, and accepted OK frames. A HOLD/FAIL call reports
        ``()`` so a previous OK change is not attributed to that frame.
        ``snapshot()`` does not update this value. Malformed input is not
        processed and leaves this value unchanged.
        """
        return self._changed_cells

    def snapshot(self) -> VoteSnapshot:
        """Current stable matrix. Non-mutating; ``changed`` is always False."""
        return self._build_snapshot(changed=False, changed_cells=())

    def reset(self) -> None:
        """Clear histories, stable letters, duplicate-frame ids, and orientation."""
        self._histories = defaultdict(lambda: deque(maxlen=self._config.window_size))
        self._stable.clear()
        self._support.clear()
        self._ingested_ids.clear()
        self._orientation = None
        self._rows = None
        self._cols = None
        self._n_frames = 0
        self._changed_cells = ()

    def reorient(self, orientation: Tuple[int, bool]) -> None:
        """Keep the votes, but expect readings with a new ``(k, mirrored)``.

        For the same paper detected again with its corners in another order.
        Votes are stored upright, so they stay valid.
        """
        if self._orientation is None:
            raise ValueError("no orientation is locked yet")
        self._orientation = (int(orientation[0]), bool(orientation[1]))

    def ingest(
        self,
        recognition: RecognitionResult,
        validation: ValidationResult,
        frame_id: Hashable,
    ) -> VoteSnapshot:
        """Fold one recognition into the vote if the frame is trusted.

        Parameters
        ----------
        recognition:
            T3 output. Per-cell ``letter`` / ``confidence`` are copied; the
            object is not mutated. Cell evidence is copied before any
            voter state changes.
        validation:
            Task 4 result. Only ``OK`` is eligible.
        frame_id:
            Caller-supplied identity for this video frame. Must not be
            ``None``. The same value is counted at most once until ``reset``.
        """
        if not isinstance(recognition, RecognitionResult):
            raise TypeError("recognition must be a RecognitionResult")
        if not isinstance(validation, ValidationResult):
            raise TypeError("validation must be a ValidationResult")
        if frame_id is None:
            raise ValueError(
                "frame_id is required; wall-clock time is not a substitute"
            )

        if validation.decision != ValidationDecision.OK:
            self._changed_cells = ()
            return self._build_snapshot(changed=False, changed_cells=())

        if frame_id in self._ingested_ids:
            self._changed_cells = ()
            return self._build_snapshot(changed=False, changed_cells=())

        orientation = (int(recognition.k), bool(recognition.mirrored))
        rows, cols = int(recognition.rows), int(recognition.cols)
        if rows <= 0 or cols <= 0:
            self._changed_cells = ()
            return self._build_snapshot(changed=False, changed_cells=())
        if not _readings_match(recognition, rows, cols):
            self._changed_cells = ()
            return self._build_snapshot(changed=False, changed_cells=())

        # Copy/validate every cell before locking orientation or dimensions.
        evidence = _copy_evidence(recognition, rows, cols, self._config.min_confidence)
        if evidence is None:
            return self._build_snapshot(changed=False, changed_cells=())

        if self._orientation is None:
            self._orientation = orientation
            self._rows = rows
            self._cols = cols
        elif orientation != self._orientation or (rows, cols) != (self._rows, self._cols):
            self._changed_cells = ()
            return self._build_snapshot(changed=False, changed_cells=())

        self._ingested_ids.add(frame_id)
        self._n_frames += 1

        changed_cells: List[Tuple[int, int]] = []
        for r in range(rows):
            for c in range(cols):
                letter, confidence = evidence[r][c]
                if letter is not None:
                    self._histories[(r, c)].append(
                        _Observation(letter=letter, confidence=confidence)
                    )
                previous = self._stable.get((r, c))
                winner, support = self._decide(self._histories[(r, c)], previous)
                self._support[(r, c)] = support
                if winner is None:
                    self._stable.pop((r, c), None)
                    continue
                self._stable[(r, c)] = winner
                if winner != previous:
                    changed_cells.append((r, c))

        self._changed_cells = tuple(changed_cells)
        return self._build_snapshot(
            changed=bool(changed_cells),
            changed_cells=self._changed_cells,
        )

    def _decide(
        self,
        history: deque,
        current: Optional[str],
    ) -> Tuple[Optional[str], float]:
        weights: Dict[str, float] = {}
        for obs in history:
            weights[obs.letter] = weights.get(obs.letter, 0.0) + obs.confidence
        if not weights:
            return current, 0.0

        total = float(sum(weights.values()))
        max_weight = max(weights.values())
        tied = [letter for letter, weight in weights.items() if weight == max_weight]
        # Equal top weight is ambiguous: never flip, never first-lock.
        if len(tied) != 1:
            if current is not None and current in weights and total > 0.0:
                return current, weights[current] / total
            return current, 0.0

        winner = tied[0]
        share = max_weight / total if total > 0.0 else 0.0
        n_obs = len(history)
        cfg = self._config

        if current is None:
            if n_obs >= cfg.min_observations and share >= cfg.min_winner_share:
                return winner, share
            return None, 0.0

        if winner == current:
            return current, share

        previous_weight = weights.get(current, 0.0)
        if (
            n_obs >= cfg.min_observations
            and share >= cfg.min_change_share
            and max_weight > previous_weight
        ):
            return winner, share
        return current, previous_weight / total if total > 0.0 else 0.0

    def _build_snapshot(
        self,
        changed: bool,
        changed_cells: tuple,
    ) -> VoteSnapshot:
        if self._rows is None or self._cols is None:
            return VoteSnapshot(
                n_frames=self._n_frames,
                changed=False,
                changed_cells=(),
            )
        matrix = np.full((self._rows, self._cols), _UNSTABLE, dtype="<U1")
        confidence_map = np.zeros((self._rows, self._cols), np.float32)
        for (r, c), letter in self._stable.items():
            matrix[r, c] = letter
            confidence_map[r, c] = np.float32(self._support.get((r, c), 0.0))
        return VoteSnapshot(
            matrix=matrix,
            confidence_map=confidence_map,
            n_frames=self._n_frames,
            changed=changed,
            changed_cells=tuple(changed_cells),
        )


def _readings_match(recognition: RecognitionResult, rows: int, cols: int) -> bool:
    readings = recognition.readings
    if not isinstance(readings, list) or len(readings) != rows:
        return False
    return all(isinstance(row, list) and len(row) == cols for row in readings)


def _copy_evidence(
    recognition: RecognitionResult,
    rows: int,
    cols: int,
    min_confidence: float,
) -> Optional[List[List[Tuple[Optional[str], float]]]]:
    """Copy letter/confidence per cell. Does not retain ``CellReading`` refs.

    Returns ``None`` if any cell is malformed (``None`` or missing required
    ``CellReading`` attributes). Out-of-range / low / non-finite confidence
    is ignored for that cell rather than rejecting the frame.
    """
    out: List[List[Tuple[Optional[str], float]]] = []
    for r in range(rows):
        row: List[Tuple[Optional[str], float]] = []
        for c in range(cols):
            parsed = _parse_cell(recognition.readings[r][c])
            if parsed is None:
                return None
            letter, confidence, blank = parsed
            if (
                blank
                or letter not in _LETTERS
                or not np.isfinite(confidence)
                or confidence < min_confidence
                or confidence > 1.0
            ):
                row.append((None, 0.0))
            else:
                row.append((letter, confidence))
        out.append(row)
    return out


def _parse_cell(cell: object) -> Optional[Tuple[str, float, bool]]:
    """Return ``(letter, confidence, blank)`` or ``None`` if ``cell`` is unusable."""
    if cell is None:
        return None
    try:
        letter = str(cell.letter)
        confidence = float(cell.confidence)
        blank = bool(cell.blank)
    except (AttributeError, TypeError, ValueError):
        return None
    return letter, confidence, blank
