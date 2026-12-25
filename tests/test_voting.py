"""Task 5 temporal voting: per-cell history, trusted-frame gating, orientation lock."""
from __future__ import annotations

import math

import numpy as np
import pytest

from ar_wordsearch.recognition.confidence import CellReading
from ar_wordsearch.recognition.letter_reader import RecognitionResult
from ar_wordsearch.tracking import (
    TemporalVoter,
    TemporalVoterConfig,
    ValidationDecision,
    ValidationResult,
    VoteSnapshot,
)


def _ok() -> ValidationResult:
    return ValidationResult(decision=ValidationDecision.OK)


def _hold() -> ValidationResult:
    return ValidationResult(decision=ValidationDecision.HOLD)


def _fail() -> ValidationResult:
    return ValidationResult(decision=ValidationDecision.FAIL)


def make_rec(
    letters,
    conf=0.90,
    *,
    rotation_deg=0,
    mirrored=False,
    blanks=None,
    cell_conf=None,
    cell_letter=None,
):
    """Build a RecognitionResult without running T3."""
    blanks = blanks or set()
    cell_conf = cell_conf or {}
    cell_letter = cell_letter or {}
    matrix = np.array([list(row) for row in letters])
    rows, cols = matrix.shape
    readings = []
    for r in range(rows):
        row = []
        for c in range(cols):
            letter = cell_letter.get((r, c), matrix[r, c])
            confidence = float(cell_conf.get((r, c), conf))
            if (r, c) in blanks:
                row.append(CellReading(r, c, "?", 0.0, 0.0, [], blank=True))
            else:
                runner = "X" if letter != "X" else "Y"
                row.append(
                    CellReading(
                        r,
                        c,
                        letter,
                        confidence,
                        0.50,
                        [(letter, confidence), (runner, 0.2), ("Z", 0.1)],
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


def _voter(**overrides) -> TemporalVoter:
    return TemporalVoter(**overrides)


def test_consistent_letter_becomes_stable():
    voter = _voter(min_observations=2, window_size=5)
    rec = make_rec(["AB", "CD"], conf=0.90)
    first = voter.ingest(rec, _ok(), 1)
    assert first.n_frames == 1
    assert np.all(first.matrix == "?")
    assert first.changed is False
    second = voter.ingest(make_rec(["AB", "CD"], conf=0.90), _ok(), 2)
    assert second.n_frames == 2
    assert second.changed is True
    np.testing.assert_array_equal(second.matrix, np.array([list("AB"), list("CD")]))
    assert set(second.changed_cells) == {(0, 0), (0, 1), (1, 0), (1, 1)}


def test_confidence_weighted_disagreement():
    voter = _voter(
        window_size=5,
        min_observations=1,
        min_winner_share=0.50,
        min_change_share=0.50,
        min_confidence=0.10,
    )
    frames = [
        make_rec(["A"], cell_conf={(0, 0): 0.90}),
        make_rec(["A"], cell_conf={(0, 0): 0.90}),
        make_rec(["B"], cell_conf={(0, 0): 0.40}),
        make_rec(["B"], cell_conf={(0, 0): 0.40}),
        make_rec(["B"], cell_conf={(0, 0): 0.40}),
    ]
    snap = None
    for i, rec in enumerate(frames, start=1):
        snap = voter.ingest(rec, _ok(), i)
    # A: 1.80, B: 1.20 — majority of *frames* is B, weighted winner is A.
    assert snap.matrix[0, 0] == "A"
    assert snap.confidence_map[0, 0] == pytest.approx(1.80 / 3.00)


def test_low_confidence_does_not_destabilize():
    voter = _voter(min_observations=2, min_confidence=0.20, min_change_share=0.60)
    for i in range(1, 4):
        snap = voter.ingest(make_rec(["A"], conf=0.90), _ok(), i)
    assert snap.matrix[0, 0] == "A"
    for i in range(4, 9):
        snap = voter.ingest(make_rec(["B"], conf=0.05), _ok(), i)
    assert snap.matrix[0, 0] == "A"
    assert snap.n_frames == 8


def test_insufficient_evidence_does_not_establish():
    voter = _voter(min_observations=3, window_size=5)
    snap = voter.ingest(make_rec(["A"], conf=0.90), _ok(), 1)
    snap = voter.ingest(make_rec(["A"], conf=0.90), _ok(), 2)
    assert snap.matrix[0, 0] == "?"
    assert snap.changed is False
    assert snap.changed_cells == ()


def test_tie_is_deterministic_no_first_lock():
    voter = _voter(
        window_size=4,
        min_observations=2,
        min_winner_share=0.50,
        min_change_share=0.50,
    )
    snap = voter.ingest(make_rec(["A"], conf=0.80), _ok(), 1)
    snap = voter.ingest(make_rec(["B"], conf=0.80), _ok(), 2)
    assert snap.matrix[0, 0] == "?"
    assert snap.changed is False


def test_tie_preserves_established_letter():
    voter = _voter(
        window_size=4,
        min_observations=2,
        min_winner_share=0.50,
        min_change_share=0.50,
    )
    voter.ingest(make_rec(["A"], conf=0.80), _ok(), 1)
    snap = voter.ingest(make_rec(["A"], conf=0.80), _ok(), 2)
    assert snap.matrix[0, 0] == "A"
    # Window A,A,B,B with equal confidence: tie, keep A.
    voter.ingest(make_rec(["B"], conf=0.80), _ok(), 3)
    snap = voter.ingest(make_rec(["B"], conf=0.80), _ok(), 4)
    assert snap.matrix[0, 0] == "A"
    assert snap.changed is False


def test_established_result_preserved_when_new_evidence_is_insufficient():
    voter = _voter(
        window_size=5,
        min_observations=2,
        min_winner_share=0.50,
        min_change_share=0.60,
    )
    for i in range(1, 4):
        voter.ingest(make_rec(["A"], conf=0.90), _ok(), i)
    # One strong B: A still has more weight and B's share is 0.90/3.60 < 0.60.
    snap = voter.ingest(make_rec(["B"], conf=0.90), _ok(), 4)
    assert snap.matrix[0, 0] == "A"
    assert snap.changed is False
    assert (0, 0) not in snap.changed_cells


def test_history_bounded_at_window_capacity():
    voter = _voter(
        window_size=2,
        min_observations=1,
        min_winner_share=0.50,
        min_change_share=0.50,
        min_confidence=0.10,
    )
    voter.ingest(make_rec(["A"], conf=0.80), _ok(), 1)
    snap = voter.ingest(make_rec(["A"], conf=0.80), _ok(), 2)
    assert snap.matrix[0, 0] == "A"
    voter.ingest(make_rec(["C"], conf=0.80), _ok(), 3)
    snap = voter.ingest(make_rec(["C"], conf=0.80), _ok(), 4)
    # Bounded window is C,C → C. An unbounded window would be A,A,C,C (tie → keep A).
    assert snap.matrix[0, 0] == "C"
    assert (0, 0) in snap.changed_cells


def test_cells_have_independent_histories():
    voter = _voter(min_observations=2)
    voter.ingest(make_rec(["AB"], cell_conf={(0, 0): 0.90, (0, 1): 0.90}), _ok(), 1)
    snap = voter.ingest(
        make_rec(["AX"], cell_conf={(0, 0): 0.90, (0, 1): 0.90}),
        _ok(),
        2,
    )
    assert snap.matrix[0, 0] == "A"
    assert snap.matrix[0, 1] == "?"
    snap = voter.ingest(
        make_rec(["AX"], cell_conf={(0, 0): 0.90, (0, 1): 0.90}),
        _ok(),
        3,
    )
    assert snap.matrix[0, 0] == "A"
    assert snap.matrix[0, 1] == "X"


def test_duplicate_frame_id_is_not_counted_twice():
    voter = _voter(min_observations=2)
    rec = make_rec(["A"], conf=0.90)
    first = voter.ingest(rec, _ok(), 7)
    second = voter.ingest(make_rec(["A"], conf=0.90), _ok(), 7)
    assert first.n_frames == 1
    assert second.n_frames == 1
    assert np.all(second.matrix == "?")
    assert second.changed is False
    third = voter.ingest(make_rec(["A"], conf=0.90), _ok(), 8)
    assert third.n_frames == 2
    assert third.matrix[0, 0] == "A"


def test_hold_does_not_contribute_evidence():
    voter = _voter(min_observations=2)
    voter.ingest(make_rec(["A"], conf=0.90), _ok(), 1)
    held = voter.ingest(make_rec(["A"], conf=0.90), _hold(), 2)
    assert held.n_frames == 1
    assert np.all(held.matrix == "?")
    assert held.changed is False
    snap = voter.ingest(make_rec(["A"], conf=0.90), _ok(), 3)
    assert snap.n_frames == 2
    assert snap.matrix[0, 0] == "A"


def test_fail_does_not_contribute_evidence():
    voter = _voter(min_observations=2)
    voter.ingest(make_rec(["A"], conf=0.90), _ok(), 1)
    failed = voter.ingest(make_rec(["A"], conf=0.90), _fail(), 2)
    assert failed.n_frames == 1
    assert np.all(failed.matrix == "?")
    snap = voter.ingest(make_rec(["A"], conf=0.90), _ok(), 3)
    assert snap.n_frames == 2
    assert snap.matrix[0, 0] == "A"


def test_ok_frames_can_contribute():
    voter = _voter(min_observations=2)
    snap = voter.ingest(make_rec(["Q"], conf=0.85), _ok(), 1)
    assert snap.n_frames == 1
    snap = voter.ingest(make_rec(["Q"], conf=0.85), _ok(), 2)
    assert snap.matrix[0, 0] == "Q"
    assert snap.changed is True


def test_hold_does_not_consume_frame_id():
    voter = _voter(min_observations=2)
    voter.ingest(make_rec(["A"], conf=0.90), _hold(), 4)
    voter.ingest(make_rec(["A"], conf=0.90), _ok(), 4)
    snap = voter.ingest(make_rec(["A"], conf=0.90), _ok(), 5)
    assert snap.matrix[0, 0] == "A"
    assert snap.n_frames == 2


def test_incompatible_orientation_is_not_mixed():
    voter = _voter(min_observations=2)
    voter.ingest(make_rec(["A"], conf=0.90, rotation_deg=90, mirrored=False), _ok(), 1)
    rejected = voter.ingest(
        make_rec(["B"], conf=0.90, rotation_deg=0, mirrored=False),
        _ok(),
        2,
    )
    assert rejected.n_frames == 1
    assert np.all(rejected.matrix == "?")
    assert voter.orientation == (1, False)
    snap = voter.ingest(
        make_rec(["A"], conf=0.90, rotation_deg=90, mirrored=False),
        _ok(),
        3,
    )
    assert snap.matrix[0, 0] == "A"
    assert snap.n_frames == 2


def test_incompatible_mirror_is_not_mixed():
    voter = _voter(min_observations=1, window_size=5)
    established = voter.ingest(make_rec(["A"], conf=0.90, mirrored=False), _ok(), 1)
    assert established.matrix[0, 0] == "A"
    rejected = voter.ingest(make_rec(["B"], conf=0.90, mirrored=True), _ok(), 2)
    assert rejected.n_frames == 1
    assert rejected.matrix[0, 0] == "A"
    assert rejected.changed is False
    assert voter.orientation == (0, False)


def test_grid_size_mismatch_is_not_mixed():
    voter = _voter(min_observations=2)
    voter.ingest(make_rec(["AB"], conf=0.90), _ok(), 1)
    rejected = voter.ingest(make_rec(["ABC"], conf=0.90), _ok(), 2)
    assert rejected.n_frames == 1
    assert rejected.matrix.shape == (1, 2)


def test_reset_clears_all_voting_state():
    voter = _voter(min_observations=2)
    voter.ingest(make_rec(["A"], conf=0.90, rotation_deg=90), _ok(), 1)
    voter.ingest(make_rec(["A"], conf=0.90, rotation_deg=90), _ok(), 2)
    assert voter.snapshot().matrix[0, 0] == "A"
    assert voter.orientation == (1, False)
    voter.reset()
    empty = voter.snapshot()
    assert empty.n_frames == 0
    assert empty.changed is False
    assert empty.matrix.shape == (0, 0)
    assert empty.changed_cells == ()
    assert voter.orientation is None
    assert voter.changed_cells == ()
    # Duplicate id and a different orientation are both accepted after reset.
    snap = voter.ingest(make_rec(["B"], conf=0.90, rotation_deg=0), _ok(), 1)
    assert snap.n_frames == 1
    assert np.all(snap.matrix == "?")
    snap = voter.ingest(make_rec(["B"], conf=0.90, rotation_deg=0), _ok(), 2)
    assert snap.matrix[0, 0] == "B"
    assert voter.orientation == (0, False)


def test_input_recognition_is_not_mutated():
    voter = _voter(min_observations=2)
    rec = make_rec(["A"], conf=0.90)
    original_letter = rec.readings[0][0].letter
    original_conf = rec.readings[0][0].confidence
    original_blank = rec.readings[0][0].blank
    voter.ingest(rec, _ok(), 1)
    assert rec.readings[0][0].letter == original_letter
    assert rec.readings[0][0].confidence == original_conf
    assert rec.readings[0][0].blank is original_blank
    rec.readings[0][0].letter = "Z"
    rec.readings[0][0].confidence = 0.99
    snap = voter.ingest(make_rec(["A"], conf=0.90), _ok(), 2)
    assert snap.matrix[0, 0] == "A"
    assert rec.readings[0][0].letter == "Z"


def test_returned_snapshot_arrays_are_independent_copies():
    voter = _voter(min_observations=2)
    voter.ingest(make_rec(["A"], conf=0.90), _ok(), 1)
    snap = voter.ingest(make_rec(["A"], conf=0.90), _ok(), 2)
    snap.matrix[0, 0] = "Z"
    snap.confidence_map[0, 0] = 0.0
    current = voter.snapshot()
    assert current.matrix[0, 0] == "A"
    assert current.changed is False


def test_blank_cells_do_not_vote():
    voter = _voter(min_observations=2)
    voter.ingest(make_rec(["A"], conf=0.90, blanks={(0, 0)}), _ok(), 1)
    snap = voter.ingest(make_rec(["A"], conf=0.90, blanks={(0, 0)}), _ok(), 2)
    assert snap.matrix[0, 0] == "?"
    assert snap.n_frames == 2


def test_frame_id_is_required():
    voter = _voter()
    with pytest.raises(ValueError, match="frame_id"):
        voter.ingest(make_rec(["A"]), _ok(), None)


def test_wrong_types_are_rejected():
    voter = _voter()
    with pytest.raises(TypeError):
        voter.ingest("not a rec", _ok(), 1)
    with pytest.raises(TypeError):
        voter.ingest(make_rec(["A"]), "ok", 1)


def test_config_validation():
    with pytest.raises(ValueError):
        TemporalVoterConfig(window_size=0)
    with pytest.raises(ValueError):
        TemporalVoterConfig(min_observations=6, window_size=5)
    with pytest.raises(ValueError):
        TemporalVoterConfig(min_confidence=1.5)
    with pytest.raises(TypeError):
        TemporalVoter(unknown_field=1)


def test_public_exports_and_defaults():
    assert TemporalVoterConfig().window_size == 5
    voter = TemporalVoter()
    snap = voter.snapshot()
    assert isinstance(snap, VoteSnapshot)
    assert snap.n_frames == 0 and snap.changed is False
    assert snap.changed_cells == ()
    assert snap.matrix.shape == (0, 0)
    from ar_wordsearch.tracking import TemporalVoter as Exported

    assert Exported is TemporalVoter


def test_majority_can_replace_established_letter():
    voter = _voter(
        window_size=5,
        min_observations=2,
        min_winner_share=0.50,
        min_change_share=0.60,
    )
    for i in range(1, 3):
        voter.ingest(make_rec(["A"], conf=0.50), _ok(), i)
    assert voter.snapshot().matrix[0, 0] == "A"
    saw_change = False
    snap = None
    for i in range(3, 8):
        snap = voter.ingest(make_rec(["B"], conf=0.90), _ok(), i)
        if (0, 0) in snap.changed_cells:
            saw_change = True
            assert snap.matrix[0, 0] == "B"
    assert snap.matrix[0, 0] == "B"
    assert saw_change is True


def _raw_rec(readings, rows=1, cols=1, rotation_deg=0, mirrored=False):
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


def _public_state(voter: TemporalVoter) -> dict:
    snap = voter.snapshot()
    return {
        "orientation": voter.orientation,
        "changed_cells": voter.changed_cells,
        "n_frames": snap.n_frames,
        "snap_changed": snap.changed,
        "snap_changed_cells": snap.changed_cells,
        "matrix": snap.matrix.copy(),
        "confidence_map": snap.confidence_map.copy(),
    }


def _assert_state_equal(before: dict, after: dict) -> None:
    assert after["orientation"] == before["orientation"]
    assert after["changed_cells"] == before["changed_cells"]
    assert after["n_frames"] == before["n_frames"]
    assert after["snap_changed"] is before["snap_changed"]
    assert after["snap_changed_cells"] == before["snap_changed_cells"]
    np.testing.assert_array_equal(after["matrix"], before["matrix"])
    np.testing.assert_array_equal(after["confidence_map"], before["confidence_map"])


# --- Malformed input and atomicity ---


def test_none_cell_does_not_lock_orientation_or_dimensions():
    voter = _voter(min_observations=1)
    snap = voter.ingest(_raw_rec([[None]]), _ok(), 1)
    assert voter.orientation is None
    assert snap.n_frames == 0
    assert snap.matrix.shape == (0, 0)
    assert voter.changed_cells == ()
    # A later valid frame with a different orientation is still accepted.
    accepted = voter.ingest(make_rec(["A"], conf=0.90, rotation_deg=90), _ok(), 1)
    assert voter.orientation == (1, False)
    assert accepted.n_frames == 1
    assert accepted.matrix[0, 0] == "A"


def test_non_cellreading_object_does_not_partially_mutate_state():
    voter = _voter(min_observations=1)
    snap = voter.ingest(_raw_rec([[object()]]), _ok(), 1)
    assert voter.orientation is None
    assert snap.n_frames == 0
    assert snap.changed is False
    assert voter.changed_cells == ()
    accepted = voter.ingest(make_rec(["Q"], conf=0.90, rotation_deg=180), _ok(), 1)
    assert voter.orientation == (2, False)
    assert accepted.n_frames == 1
    assert accepted.matrix[0, 0] == "Q"


def test_malformed_cell_rejects_whole_frame_not_partial_cells():
    voter = _voter(min_observations=1, window_size=2)
    rec = make_rec(["AB"], conf=0.90)
    rec.readings[0][1] = None
    snap = voter.ingest(rec, _ok(), 1)
    assert voter.orientation is None
    assert snap.n_frames == 0
    assert snap.matrix.shape == (0, 0)
    # Frame id 1 is reusable; only the valid follow-up should vote.
    follow = voter.ingest(make_rec(["AB"], conf=0.90), _ok(), 1)
    assert follow.n_frames == 1
    np.testing.assert_array_equal(follow.matrix, np.array([list("AB")]))


def test_malformed_input_after_init_does_not_alter_existing_state():
    voter = _voter(window_size=2, min_observations=2, min_winner_share=0.50)
    voter.ingest(make_rec(["A"], conf=0.90, rotation_deg=90), _ok(), 1)
    established = voter.ingest(make_rec(["A"], conf=0.90, rotation_deg=90), _ok(), 2)
    assert established.matrix[0, 0] == "A"
    assert established.changed is True
    before = _public_state(voter)
    last_change = voter.changed_cells

    malformed = make_rec(["B"], conf=0.99, rotation_deg=90)
    malformed.readings[0][0] = None
    rejected = voter.ingest(malformed, _ok(), 3)
    assert rejected.changed is False
    assert rejected.changed_cells == ()
    _assert_state_equal(before, _public_state(voter))
    assert voter.changed_cells == last_change

    # Frame id 3 was not consumed; a valid retry still votes.
    # window_size=2: history is A,A then this A stays A.
    retry = voter.ingest(make_rec(["A"], conf=0.90, rotation_deg=90), _ok(), 3)
    assert retry.n_frames == 3
    assert retry.matrix[0, 0] == "A"
    assert voter.orientation == (1, False)


def test_malformed_input_does_not_leak_into_cell_history():
    voter = _voter(
        window_size=2,
        min_observations=2,
        min_winner_share=0.50,
        min_change_share=0.50,
    )
    voter.ingest(make_rec(["A"], conf=0.90), _ok(), 1)
    malformed = _raw_rec([[object()]])
    voter.ingest(malformed, _ok(), 99)
    snap = voter.ingest(make_rec(["A"], conf=0.90), _ok(), 2)
    # If the malformed object had been stored, window would be mixed
    # and this second A would not establish. History must still be A,A.
    assert snap.matrix[0, 0] == "A"
    assert snap.n_frames == 2
    retry = voter.ingest(make_rec(["A"], conf=0.90), _ok(), 99)
    assert retry.n_frames == 3


# --- Confidence (T3 NCC contract is [0, 1]) ---


def test_nan_confidence_is_ignored():
    voter = _voter(min_observations=1, min_confidence=0.20)
    snap = voter.ingest(make_rec(["A"], cell_conf={(0, 0): float("nan")}), _ok(), 1)
    assert snap.n_frames == 1
    assert snap.matrix[0, 0] == "?"
    assert voter.orientation == (0, False)


def test_positive_and_negative_infinity_confidence_are_ignored():
    voter = _voter(min_observations=1, min_confidence=0.20)
    pos = voter.ingest(make_rec(["A"], cell_conf={(0, 0): float("inf")}), _ok(), 1)
    assert pos.n_frames == 1
    assert pos.matrix[0, 0] == "?"
    neg = voter.ingest(make_rec(["A"], cell_conf={(0, 0): float("-inf")}), _ok(), 2)
    assert neg.n_frames == 2
    assert neg.matrix[0, 0] == "?"


def test_negative_confidence_is_ignored():
    voter = _voter(min_observations=1, min_confidence=0.20)
    snap = voter.ingest(make_rec(["A"], cell_conf={(0, 0): -0.50}), _ok(), 1)
    assert snap.n_frames == 1
    assert snap.matrix[0, 0] == "?"


def test_confidence_above_one_is_ignored():
    voter = _voter(min_observations=1, min_confidence=0.20)
    snap = voter.ingest(make_rec(["A"], cell_conf={(0, 0): 1.5}), _ok(), 1)
    assert snap.n_frames == 1
    assert snap.matrix[0, 0] == "?"
    # A later in-range observation of a different letter must not be
    # out-voted by the discarded 1.5 weight.
    snap = voter.ingest(make_rec(["B"], cell_conf={(0, 0): 0.90}), _ok(), 2)
    assert snap.matrix[0, 0] == "B"


def test_confidence_of_one_is_accepted():
    voter = _voter(min_observations=1, min_confidence=0.20)
    snap = voter.ingest(make_rec(["A"], cell_conf={(0, 0): 1.0}), _ok(), 1)
    assert snap.matrix[0, 0] == "A"
    assert snap.n_frames == 1


def test_exact_min_confidence_boundary_and_just_below():
    voter = _voter(min_observations=1, min_confidence=0.20)
    at = voter.ingest(make_rec(["A"], cell_conf={(0, 0): 0.20}), _ok(), 1)
    assert at.matrix[0, 0] == "A"
    below = _voter(min_observations=1, min_confidence=0.20)
    just_below = math.nextafter(0.20, 0.0)
    snap = below.ingest(make_rec(["A"], cell_conf={(0, 0): just_below}), _ok(), 1)
    assert snap.n_frames == 1
    assert snap.matrix[0, 0] == "?"


# --- Change-event semantics ---


def test_successful_ok_ingest_reports_changed_cells():
    voter = _voter(min_observations=2)
    first = voter.ingest(make_rec(["AB"], conf=0.90), _ok(), 1)
    assert first.changed is False
    assert first.changed_cells == ()
    assert voter.changed_cells == ()
    second = voter.ingest(make_rec(["AB"], conf=0.90), _ok(), 2)
    assert second.changed is True
    assert set(second.changed_cells) == {(0, 0), (0, 1)}
    assert set(voter.changed_cells) == {(0, 0), (0, 1)}


def test_hold_after_changed_ok_does_not_report_or_attribute_a_change():
    voter = _voter(min_observations=2)
    voter.ingest(make_rec(["A"], conf=0.90), _ok(), 1)
    ok_snap = voter.ingest(make_rec(["A"], conf=0.90), _ok(), 2)
    assert ok_snap.changed is True
    assert (0, 0) in ok_snap.changed_cells
    hold_snap = voter.ingest(make_rec(["B"], conf=0.99), _hold(), 3)
    assert hold_snap.changed is False
    assert hold_snap.changed_cells == ()
    assert hold_snap.matrix[0, 0] == "A"
    assert hold_snap.n_frames == 2
    # Last processed call was HOLD: empty event, previous OK change is not
    # attributed to this frame.
    assert voter.changed_cells == ()


def test_fail_after_changed_ok_does_not_report_or_attribute_a_change():
    voter = _voter(min_observations=2)
    voter.ingest(make_rec(["A"], conf=0.90), _ok(), 1)
    ok_snap = voter.ingest(make_rec(["A"], conf=0.90), _ok(), 2)
    assert (0, 0) in ok_snap.changed_cells
    fail_snap = voter.ingest(make_rec(["B"], conf=0.99), _fail(), 3)
    assert fail_snap.changed is False
    assert fail_snap.changed_cells == ()
    assert fail_snap.matrix[0, 0] == "A"
    assert fail_snap.n_frames == 2
    assert voter.changed_cells == ()


def test_snapshot_does_not_mutate_last_ingest_state():
    voter = _voter(min_observations=2)
    voter.ingest(make_rec(["A"], conf=0.90), _ok(), 1)
    ok_snap = voter.ingest(make_rec(["A"], conf=0.90), _ok(), 2)
    last_event = ok_snap.changed_cells
    assert last_event != ()
    assert voter.changed_cells == last_event
    view = voter.snapshot()
    assert view.changed is False
    assert view.changed_cells == ()
    np.testing.assert_array_equal(view.matrix, ok_snap.matrix)
    assert voter.changed_cells == last_event
    again = voter.snapshot()
    assert again.changed is False
    assert again.changed_cells == ()
    np.testing.assert_array_equal(again.matrix, view.matrix)
    assert voter.changed_cells == last_event


def test_hold_fail_ok_snapshot_sequence_keeps_change_events_consistent():
    voter = _voter(min_observations=2)
    voter.ingest(make_rec(["A"], conf=0.90), _ok(), 1)
    ok_snap = voter.ingest(make_rec(["A"], conf=0.90), _ok(), 2)
    assert set(ok_snap.changed_cells) == {(0, 0)}
    hold_snap = voter.ingest(make_rec(["A"], conf=0.90), _hold(), 3)
    assert hold_snap.changed_cells == ()
    assert voter.changed_cells == ()
    fail_snap = voter.ingest(make_rec(["A"], conf=0.90), _fail(), 4)
    assert fail_snap.changed_cells == ()
    assert voter.changed_cells == ()
    view = voter.snapshot()
    assert view.changed is False
    assert view.changed_cells == ()
    assert view.matrix[0, 0] == "A"
    assert voter.changed_cells == ()
    # A later OK that does not flip the letter reports no new change.
    stable = voter.ingest(make_rec(["A"], conf=0.90), _ok(), 5)
    assert stable.matrix[0, 0] == "A"
    assert (0, 0) not in stable.changed_cells
    assert voter.changed_cells == stable.changed_cells


# --- Existing threshold boundaries ---


def test_exact_min_winner_share_boundary():
    voter = _voter(
        window_size=5,
        min_observations=3,
        min_winner_share=0.50,
        min_change_share=0.50,
        min_confidence=0.10,
    )
    voter.ingest(make_rec(["A"], cell_conf={(0, 0): 1.0}), _ok(), 1)
    voter.ingest(make_rec(["B"], cell_conf={(0, 0): 0.5}), _ok(), 2)
    at = voter.ingest(make_rec(["C"], cell_conf={(0, 0): 0.5}), _ok(), 3)
    # A=1.0, B=0.5, C=0.5 → unique winner A at share 1.0/2.0 = 0.50.
    assert at.matrix[0, 0] == "A"
    assert (0, 0) in at.changed_cells

    below = _voter(
        window_size=5,
        min_observations=3,
        min_winner_share=0.50,
        min_change_share=0.50,
        min_confidence=0.10,
    )
    below.ingest(make_rec(["A"], cell_conf={(0, 0): 0.49}), _ok(), 1)
    below.ingest(make_rec(["B"], cell_conf={(0, 0): 0.26}), _ok(), 2)
    missed = below.ingest(make_rec(["C"], cell_conf={(0, 0): 0.25}), _ok(), 3)
    # 0.49 / 1.00 < 0.50.
    assert missed.matrix[0, 0] == "?"
    assert missed.changed is False


def test_exact_min_change_share_boundary():
    voter = _voter(
        window_size=5,
        min_observations=2,
        min_winner_share=0.50,
        min_change_share=0.60,
        min_confidence=0.10,
    )
    voter.ingest(make_rec(["A"], cell_conf={(0, 0): 0.50}), _ok(), 1)
    established = voter.ingest(make_rec(["A"], cell_conf={(0, 0): 0.50}), _ok(), 2)
    assert established.matrix[0, 0] == "A"
    voter.ingest(make_rec(["B"], cell_conf={(0, 0): 0.75}), _ok(), 3)
    at = voter.ingest(make_rec(["B"], cell_conf={(0, 0): 0.75}), _ok(), 4)
    # A=1.0, B=1.5 → B share 1.5/2.5 = 0.60 and B weight > A weight.
    assert at.matrix[0, 0] == "B"
    assert (0, 0) in at.changed_cells

    below = _voter(
        window_size=5,
        min_observations=2,
        min_winner_share=0.50,
        min_change_share=0.60,
        min_confidence=0.10,
    )
    below.ingest(make_rec(["A"], cell_conf={(0, 0): 0.50}), _ok(), 1)
    below.ingest(make_rec(["A"], cell_conf={(0, 0): 0.50}), _ok(), 2)
    below.ingest(make_rec(["B"], cell_conf={(0, 0): 0.74}), _ok(), 3)
    missed = below.ingest(make_rec(["B"], cell_conf={(0, 0): 0.74}), _ok(), 4)
    # A=1.0, B=1.48 → 1.48/2.48 < 0.60, keep A.
    assert missed.matrix[0, 0] == "A"
    assert missed.changed is False


def test_genuine_tie_does_not_establish_or_flip():
    voter = _voter(
        window_size=4,
        min_observations=2,
        min_winner_share=0.50,
        min_change_share=0.50,
        min_confidence=0.10,
    )
    first_lock = voter.ingest(make_rec(["A"], conf=0.80), _ok(), 1)
    tied = voter.ingest(make_rec(["B"], conf=0.80), _ok(), 2)
    assert first_lock.matrix[0, 0] == "?"
    assert tied.matrix[0, 0] == "?"
    assert tied.changed is False

    keeper = _voter(
        window_size=4,
        min_observations=2,
        min_winner_share=0.50,
        min_change_share=0.50,
        min_confidence=0.10,
    )
    keeper.ingest(make_rec(["A"], conf=0.80), _ok(), 1)
    keeper.ingest(make_rec(["A"], conf=0.80), _ok(), 2)
    keeper.ingest(make_rec(["B"], conf=0.80), _ok(), 3)
    preserved = keeper.ingest(make_rec(["B"], conf=0.80), _ok(), 4)
    assert preserved.matrix[0, 0] == "A"
    assert preserved.changed is False


def test_three_way_tie_does_not_first_lock():
    voter = _voter(
        window_size=3,
        min_observations=3,
        min_winner_share=0.30,
        min_change_share=0.30,
        min_confidence=0.10,
    )
    voter.ingest(make_rec(["A"], conf=0.90), _ok(), 1)
    voter.ingest(make_rec(["B"], conf=0.90), _ok(), 2)
    snap = voter.ingest(make_rec(["C"], conf=0.90), _ok(), 3)
    # Each letter has share 1/3 >= 0.30 and n_obs meets the minimum, but
    # equal top weight is a three-way tie so the cell stays unstable.
    assert snap.matrix[0, 0] == "?"
    assert snap.changed is False
    assert snap.changed_cells == ()

    keeper = _voter(
        window_size=3,
        min_observations=2,
        min_winner_share=0.50,
        min_change_share=0.30,
        min_confidence=0.10,
    )
    keeper.ingest(make_rec(["A"], conf=0.90), _ok(), 1)
    keeper.ingest(make_rec(["A"], conf=0.90), _ok(), 2)
    assert keeper.snapshot().matrix[0, 0] == "A"
    keeper.ingest(make_rec(["B"], conf=0.90), _ok(), 3)
    preserved = keeper.ingest(make_rec(["C"], conf=0.90), _ok(), 4)
    # Window is A,B,C at equal weight; keep the established letter.
    assert preserved.matrix[0, 0] == "A"
    assert preserved.changed is False
