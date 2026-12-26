"""Task 6 paper identity: Score A / Score B, FSM events, voter reset policy."""
from __future__ import annotations

import numpy as np
import pytest

from ar_wordsearch.grid.detection import GridResult
from ar_wordsearch.recognition.confidence import CellReading
from ar_wordsearch.recognition.letter_reader import RecognitionResult
from ar_wordsearch.recognition.templates import inverse_transform, transform
from ar_wordsearch.tracking import (
    IdentityDecision,
    IdentityLabel,
    IdentityObservation,
    PaperIdentity,
    PaperIdentityConfig,
    TemporalVoter,
    TrackingState,
    TrackingStateMachine,
    ValidationDecision,
    ValidationResult,
    apply_identity_decision,
)
from ar_wordsearch.tracking.state_machine import (
    GridObservation,
    ReadOutcome,
)

ORIENTATIONS = [(k, m) for m in (False, True) for k in range(4)]
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def make_matrix(rows=8, cols=8):
    """Non-symmetric A–Z grid large enough for the comparable-cell floor."""
    matrix = np.empty((rows, cols), dtype="<U1")
    for r in range(rows):
        for c in range(cols):
            matrix[r, c] = LETTERS[(r * cols + c + r) % 26]
    return matrix


def unrelated_matrix(matrix):
    out = np.empty_like(matrix)
    for r in range(matrix.shape[0]):
        for c in range(matrix.shape[1]):
            out[r, c] = LETTERS[25 - LETTERS.index(str(matrix[r, c]))]
    return out


def flip_cells(matrix, count, replacement="Z"):
    out = matrix.copy()
    flipped = 0
    for r in range(out.shape[0]):
        for c in range(out.shape[1]):
            if flipped >= count:
                return out
            if out[r, c] == replacement:
                out[r, c] = "Y" if replacement == "Z" else "Z"
            else:
                out[r, c] = replacement
            flipped += 1
    return out


def make_rec(
    letters,
    conf=0.90,
    *,
    rotation_deg=0,
    mirrored=False,
    blanks=None,
):
    blanks = blanks or set()
    if isinstance(letters, np.ndarray):
        matrix = np.array(letters, dtype="<U1")
    else:
        matrix = np.array([list(row) for row in letters], dtype="<U1")
    rows, cols = matrix.shape
    readings = []
    for r in range(rows):
        row = []
        for c in range(cols):
            letter = matrix[r, c]
            if (r, c) in blanks:
                row.append(CellReading(r, c, "?", 0.0, 0.0, [], blank=True))
            else:
                runner = "X" if letter != "X" else "Y"
                row.append(
                    CellReading(
                        r,
                        c,
                        letter,
                        float(conf),
                        0.50,
                        [(letter, float(conf)), (runner, 0.2), ("Z", 0.1)],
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


def _stub_grid(rows=8, cols=8) -> GridResult:
    cs = 8
    corners = np.float32([[0, 0], [80, 0], [80, 80], [0, 80]])
    identity = np.eye(3, dtype=np.float64)
    return GridResult(
        rows=rows,
        cols=cols,
        corners=corners,
        outer_corners=corners.copy(),
        H=identity,
        H_inv=identity.copy(),
        cell_size=cs,
        warped=np.zeros((rows * cs, cols * cs), np.uint8),
        centers=np.zeros((rows, cols, 2), np.float32),
        neighbors={},
        confidence=1.0,
        coverage=1.0,
    )


def _ok() -> ValidationResult:
    return ValidationResult(decision=ValidationDecision.OK)


def _fail() -> ValidationResult:
    return ValidationResult(decision=ValidationDecision.FAIL)


def _identity(**overrides) -> PaperIdentity:
    return PaperIdentity(**overrides)


def _lock_matrix(matrix, orientation=(0, False), **overrides) -> PaperIdentity:
    identity = _identity(**overrides)
    k, mirrored = orientation
    identity.lock(matrix.shape[0], matrix.shape[1], matrix, (k, mirrored))
    return identity


def _obs(
    identity_or_state,
    rec=None,
    *,
    state=None,
    validation=None,
    grid=None,
    tracking_valid=False,
) -> IdentityObservation:
    if state is None:
        state = (
            identity_or_state
            if isinstance(identity_or_state, TrackingState)
            else TrackingState.TRACK
        )
    if validation is None and state is TrackingState.TRACK:
        validation = _ok()
    return IdentityObservation(
        state=state,
        recognition=rec,
        validation=validation,
        grid=grid,
        tracking_valid=tracking_valid,
    )


def _seed_voter(matrix, orientation=(0, False)) -> TemporalVoter:
    voter = TemporalVoter(min_observations=2)
    k, mirrored = orientation
    rec = make_rec(matrix, rotation_deg=90 * k, mirrored=mirrored)
    voter.ingest(rec, _ok(), 1)
    voter.ingest(rec, _ok(), 2)
    return voter


def _to_track(fsm: TrackingStateMachine, rows=8, cols=8) -> None:
    fsm.on_search_result(GridObservation(valid=True, rows=rows, cols=cols))
    for _ in range(fsm.config.lock_confirmations):
        fsm.on_lock_confirmation(GridObservation(valid=True, rows=rows, cols=cols))
    fsm.on_read_result(ReadOutcome(success=True))


def _to_lost(fsm: TrackingStateMachine, rows=8, cols=8) -> None:
    _to_track(fsm, rows, cols)
    fsm.on_track_validation(_fail())


def _voter_key(voter: TemporalVoter):
    snap = voter.snapshot()
    return voter.orientation, snap.n_frames, snap.matrix.copy()


def test_public_exports_and_defaults():
    cfg = PaperIdentityConfig()
    assert cfg.same_threshold == 0.15
    assert cfg.different_threshold == 0.60
    assert cfg.track_ok_different_threshold == 0.70
    assert cfg.min_comparable_cells == 8
    assert cfg.min_comparable_fraction == 0.25
    assert cfg.blank_fraction_veto == 0.20
    from ar_wordsearch.tracking import PaperIdentity as Exported

    assert Exported is PaperIdentity
    assert IdentityLabel.SAME == "same"
    assert IdentityLabel.DIFFERENT == "different"
    assert IdentityLabel.UNCERTAIN == "uncertain"


def test_config_rejects_unknown_and_invalid():
    with pytest.raises(TypeError):
        PaperIdentity(not_a_field=1)
    with pytest.raises(ValueError):
        PaperIdentityConfig(same_threshold=0.6, different_threshold=0.35)
    with pytest.raises(ValueError):
        PaperIdentityConfig(min_comparable_cells=0)


@pytest.mark.parametrize("orientation", ORIENTATIONS)
def test_same_upright_matrix_under_all_eight_declared_orientations_is_same(orientation):
    matrix = make_matrix()
    identity = _lock_matrix(matrix, (0, False))
    k, mirrored = orientation
    rec = make_rec(matrix, rotation_deg=90 * k, mirrored=mirrored)
    decision = identity.evaluate(_obs(TrackingState.TRACK, rec))
    assert decision.label is IdentityLabel.SAME
    assert decision.score_a == 0.0
    assert decision.score_a is not None
    if orientation == (0, False):
        assert decision.score_b == 0.0
    else:
        assert decision.score_b is not None
        assert decision.score_b > decision.score_a


@pytest.mark.parametrize("orientation", [pair for pair in ORIENTATIONS if pair != (0, False)])
def test_same_warp_orientation_repick_is_uncertain(orientation):
    matrix = make_matrix()
    lock_k, lock_m = 0, False
    identity = _lock_matrix(matrix, (lock_k, lock_m))
    warp = transform(matrix, lock_k, lock_m)
    k, mirrored = orientation
    new_matrix = inverse_transform(warp, k, mirrored)
    rec = make_rec(new_matrix, rotation_deg=90 * k, mirrored=mirrored)
    decision = identity.evaluate(_obs(TrackingState.TRACK, rec))
    assert decision.label is IdentityLabel.UNCERTAIN
    assert decision.score_a is not None and decision.score_a > 0.5
    assert decision.score_b is not None and decision.score_b < 0.15
    assert "ambiguous" in decision.reason


@pytest.mark.parametrize("orientation", [pair for pair in ORIENTATIONS if pair != (0, False)])
def test_ambiguous_same_warp_does_not_reset_voter_or_replace_paper(orientation):
    matrix = make_matrix()
    voter = _seed_voter(matrix, (0, False))
    identity = _identity()
    identity.lock_from_voter(voter)
    fsm = TrackingStateMachine(lock_confirmations=1)
    _to_track(fsm)
    before = _voter_key(voter)

    warp = transform(matrix, 0, False)
    k, mirrored = orientation
    rec = make_rec(inverse_transform(warp, k, mirrored), rotation_deg=90 * k, mirrored=mirrored)
    decision = identity.evaluate(_obs(TrackingState.TRACK, rec))
    result = apply_identity_decision(decision, fsm, voter, identity)

    assert decision.label is IdentityLabel.UNCERTAIN
    assert result is None
    assert fsm.state is TrackingState.TRACK
    after = _voter_key(voter)
    assert after[0] == before[0]
    assert after[1] == before[1]
    np.testing.assert_array_equal(after[2], before[2])
    assert identity.orientation == (0, False)


def test_rotated_content_with_declared_orientation_equal_lock_is_different():
    matrix = make_matrix()
    identity = _lock_matrix(matrix, (0, False))
    rotated = transform(matrix, 1, False)
    rec = make_rec(rotated, rotation_deg=0, mirrored=False)
    decision = identity.evaluate(_obs(TrackingState.TRACK, rec))
    assert decision.label is not IdentityLabel.SAME
    assert decision.label is IdentityLabel.DIFFERENT
    assert decision.score_a is not None and decision.score_a >= 0.50
    assert decision.score_b is not None
    assert abs(decision.score_a - decision.score_b) < 1e-12


def test_mirrored_content_with_declared_orientation_equal_lock_is_not_same():
    matrix = make_matrix()
    identity = _lock_matrix(matrix, (0, False))
    mirrored = transform(matrix, 0, True)
    rec = make_rec(mirrored, rotation_deg=0, mirrored=False)
    decision = identity.evaluate(_obs(TrackingState.TRACK, rec))
    assert decision.label is not IdentityLabel.SAME
    assert decision.score_a is not None and decision.score_a > 0.15
    if decision.score_a >= 0.50:
        assert decision.label is IdentityLabel.DIFFERENT


def test_unrelated_matrix_is_different_through_score_a_regardless_of_score_b():
    matrix = make_matrix()
    identity = _lock_matrix(matrix, (0, False))
    rec = make_rec(unrelated_matrix(matrix), rotation_deg=90, mirrored=True)
    decision = identity.evaluate(_obs(TrackingState.TRACK, rec))
    assert decision.label is IdentityLabel.DIFFERENT
    assert decision.score_a is not None and decision.score_a >= 0.50
    assert decision.reason == "different paper (score A)"


def test_lost_same_with_usable_recovery_returns_to_track_and_keeps_voter():
    matrix = make_matrix()
    voter = _seed_voter(matrix)
    identity = _identity()
    identity.lock_from_voter(voter)
    fsm = TrackingStateMachine(lock_confirmations=1, lost_timeout_frames=15)
    _to_lost(fsm)
    before = _voter_key(voter)

    rec = make_rec(matrix, rotation_deg=90, mirrored=False)
    decision = identity.evaluate(
        _obs(TrackingState.LOST, rec, validation=_fail(), tracking_valid=True)
    )
    result = apply_identity_decision(decision, fsm, voter, identity)

    assert decision.label is IdentityLabel.SAME
    assert result is not None and result.accepted
    assert result.transitioned
    assert fsm.state is TrackingState.TRACK
    after = _voter_key(voter)
    assert after[0] == before[0]
    assert after[1] == before[1]
    np.testing.assert_array_equal(after[2], before[2])


@pytest.mark.parametrize("state", [TrackingState.TRACK, TrackingState.LOST])
@pytest.mark.parametrize(
    "conf, label", [(0.80, IdentityLabel.UNCERTAIN), (0.90, IdentityLabel.DIFFERENT)]
)
def test_blurred_low_confidence_read_cannot_call_the_paper_different(state, conf, label):
    locked = np.full((8, 8), "A", dtype="<U1")
    other = np.full((8, 8), "B", dtype="<U1")
    decision = _lock_matrix(locked).evaluate(_obs(state, make_rec(other, conf)))
    assert decision.label is label


def test_lost_different_with_valid_dimensions_locks_and_resets_voter():
    matrix = make_matrix()
    voter = _seed_voter(matrix)
    identity = _identity()
    identity.lock_from_voter(voter)
    fsm = TrackingStateMachine(lock_confirmations=1)
    _to_lost(fsm)

    rec = make_rec(unrelated_matrix(matrix), rotation_deg=0, mirrored=False)
    decision = identity.evaluate(
        _obs(TrackingState.LOST, rec, validation=_fail(), tracking_valid=False)
    )
    result = apply_identity_decision(decision, fsm, voter, identity)

    assert decision.label is IdentityLabel.DIFFERENT
    assert result is not None and result.accepted
    assert fsm.state is TrackingState.LOCK
    assert fsm.expected_rows == 8
    assert fsm.expected_cols == 8
    assert fsm.confirmation_count == 0
    assert voter.orientation is None
    assert voter.snapshot().n_frames == 0
    assert identity.rows is None


def test_lost_uncertain_keeps_voter_and_obeys_existing_timeout():
    matrix = make_matrix()
    voter = _seed_voter(matrix)
    identity = _identity()
    identity.lock_from_voter(voter)
    fsm = TrackingStateMachine(lock_confirmations=1, lost_timeout_frames=3)
    _to_lost(fsm)
    before = _voter_key(voter)

    warp = transform(matrix, 0, False)
    rec = make_rec(inverse_transform(warp, 1, False), rotation_deg=90, mirrored=False)
    for frame in range(2):
        decision = identity.evaluate(
            _obs(TrackingState.LOST, rec, validation=_fail(), tracking_valid=False)
        )
        result = apply_identity_decision(decision, fsm, voter, identity)
        assert decision.label is IdentityLabel.UNCERTAIN
        assert result is not None and result.accepted
        assert fsm.state is TrackingState.LOST
        assert fsm.lost_frame_count == frame + 1

    decision = identity.evaluate(
        _obs(TrackingState.LOST, rec, validation=_fail(), tracking_valid=False)
    )
    result = apply_identity_decision(decision, fsm, voter, identity)
    assert result is not None and result.transitioned
    assert fsm.state is TrackingState.SEARCH
    after = _voter_key(voter)
    assert after[0] == before[0]
    assert after[1] == before[1]
    np.testing.assert_array_equal(after[2], before[2])
    assert identity.orientation == (0, False)


def test_track_different_uses_existing_replacement_and_resets_voter():
    matrix = make_matrix()
    voter = _seed_voter(matrix)
    identity = _identity()
    identity.lock_from_voter(voter)
    fsm = TrackingStateMachine(lock_confirmations=1)
    _to_track(fsm)

    rec = make_rec(make_matrix(12, 12), rotation_deg=0, mirrored=False)
    decision = identity.evaluate(_obs(TrackingState.TRACK, rec))
    result = apply_identity_decision(decision, fsm, voter, identity)

    assert decision.label is IdentityLabel.DIFFERENT
    assert result is not None and result.accepted
    assert result.transitioned
    assert fsm.state is TrackingState.LOCK
    assert fsm.expected_rows == 12
    assert fsm.expected_cols == 12
    assert fsm.confirmation_count == 0
    assert voter.orientation is None
    assert voter.snapshot().n_frames == 0
    assert identity.rows is None


def test_track_same_does_not_reset_voter_or_leave_track():
    matrix = make_matrix()
    voter = _seed_voter(matrix)
    identity = _identity()
    identity.lock_from_voter(voter)
    fsm = TrackingStateMachine(lock_confirmations=1)
    _to_track(fsm)
    before = _voter_key(voter)
    rec = make_rec(matrix, rotation_deg=90, mirrored=False)
    decision = identity.evaluate(_obs(TrackingState.TRACK, rec))
    result = apply_identity_decision(decision, fsm, voter, identity)
    assert decision.label is IdentityLabel.SAME
    assert result is None
    assert fsm.state is TrackingState.TRACK
    after = _voter_key(voter)
    assert after[0] == before[0]
    assert after[1] == before[1]
    np.testing.assert_array_equal(after[2], before[2])


def test_track_uncertain_does_not_replace_or_reset_voter():
    matrix = make_matrix()
    voter = _seed_voter(matrix)
    identity = _identity()
    identity.lock_from_voter(voter)
    fsm = TrackingStateMachine(lock_confirmations=1)
    _to_track(fsm)
    before = _voter_key(voter)

    rec = make_rec(flip_cells(matrix, 14), rotation_deg=0, mirrored=False)
    decision = identity.evaluate(_obs(TrackingState.TRACK, rec))
    result = apply_identity_decision(decision, fsm, voter, identity)

    assert decision.label is IdentityLabel.UNCERTAIN
    assert result is None
    assert fsm.state is TrackingState.TRACK
    after = _voter_key(voter)
    assert after[0] == before[0]
    assert after[1] == before[1]
    np.testing.assert_array_equal(after[2], before[2])


def test_non_identity_lock_same_upright_content_different_declared_orientation():
    matrix = make_matrix()
    lock_orientation = (1, True)
    identity = _lock_matrix(matrix, lock_orientation)
    rec = make_rec(matrix, rotation_deg=180, mirrored=False)
    decision = identity.evaluate(_obs(TrackingState.TRACK, rec))
    assert decision.label is IdentityLabel.SAME
    assert decision.score_a == 0.0
    assert rec.k != lock_orientation[0] or rec.mirrored != lock_orientation[1]


def test_non_identity_lock_same_warp_repick_is_uncertain():
    matrix = make_matrix()
    lock_k, lock_m = 1, True
    identity = _lock_matrix(matrix, (lock_k, lock_m))
    warp = transform(matrix, lock_k, lock_m)
    new_k, new_m = 2, False
    new_matrix = inverse_transform(warp, new_k, new_m)
    rec = make_rec(new_matrix, rotation_deg=90 * new_k, mirrored=new_m)
    decision = identity.evaluate(_obs(TrackingState.TRACK, rec))
    assert decision.label is IdentityLabel.UNCERTAIN
    assert decision.score_a is not None and decision.score_a > 0.5
    assert decision.score_b is not None and decision.score_b < 0.15


def test_same_size_blank_heavy_recognition_is_not_different():
    matrix = make_matrix()
    identity = _lock_matrix(matrix, (0, False))
    blanks = {(r, c) for r in range(8) for c in range(8) if (r * 8 + c) < 13}
    rec = make_rec(unrelated_matrix(matrix), blanks=blanks)
    decision = identity.evaluate(_obs(TrackingState.TRACK, rec))
    assert decision.blank_fraction is not None
    assert decision.blank_fraction >= 0.20
    assert decision.label is not IdentityLabel.DIFFERENT
    assert decision.label is IdentityLabel.UNCERTAIN


def test_insufficient_comparable_cells_is_uncertain():
    matrix = make_matrix()
    identity = _lock_matrix(matrix, (0, False))
    blanks = {(r, c) for r in range(8) for c in range(8) if (r, c) != (0, 0) and (r, c) != (0, 1)}
    rec = make_rec(unrelated_matrix(matrix), blanks=blanks)
    decision = identity.evaluate(_obs(TrackingState.TRACK, rec))
    assert decision.label is IdentityLabel.UNCERTAIN
    assert decision.comparable_cells < 16
    assert "insufficient comparable" in decision.reason


def test_nonsquare_transposed_dimensions_compare_letters_not_immediate_different():
    matrix = make_matrix(8, 10)
    identity = _lock_matrix(matrix, (0, False))
    transposed = transform(matrix, 1, False)
    assert transposed.shape == (10, 8)
    rec = make_rec(transposed, rotation_deg=90, mirrored=False)
    decision = identity.evaluate(_obs(TrackingState.TRACK, rec))
    assert decision.label is not IdentityLabel.DIFFERENT
    assert decision.label is IdentityLabel.UNCERTAIN
    assert decision.score_a is None
    assert decision.rows == 10
    assert decision.cols == 8


def test_other_valid_dimension_mismatch_is_different():
    matrix = make_matrix(8, 8)
    identity = _lock_matrix(matrix, (0, False))
    rec = make_rec(make_matrix(12, 10), rotation_deg=0, mirrored=False)
    decision = identity.evaluate(_obs(TrackingState.TRACK, rec))
    assert decision.label is IdentityLabel.DIFFERENT
    assert decision.score_a is None
    assert decision.score_b is None
    assert decision.reason == "grid size mismatch"
    assert decision.rows == 12
    assert decision.cols == 10


def test_invalid_or_malformed_recognition_is_uncertain_without_corrupting_lock():
    matrix = make_matrix()
    identity = _lock_matrix(matrix, (0, False))

    empty = RecognitionResult(0, False, 0, 0, [], np.zeros((0, 0, 2), int), [], 64)
    missing = identity.evaluate(_obs(TrackingState.TRACK, empty))
    assert missing.label is IdentityLabel.UNCERTAIN
    assert missing.score_a is None

    malformed = make_rec(matrix)
    malformed.readings[0][0] = None
    bad = identity.evaluate(_obs(TrackingState.TRACK, malformed))
    assert bad.label is IdentityLabel.UNCERTAIN
    assert identity.rows == 8
    assert identity.cols == 8
    assert identity.orientation == (0, False)

    none_obs = identity.evaluate(
        IdentityObservation(state=TrackingState.TRACK, recognition=None, validation=_ok())
    )
    assert none_obs.label is IdentityLabel.UNCERTAIN

    good = identity.evaluate(_obs(TrackingState.TRACK, make_rec(matrix)))
    assert good.label is IdentityLabel.SAME


def test_track_ok_uses_stricter_different_threshold():
    matrix = make_matrix()
    identity = _lock_matrix(matrix, (0, False))
    rec = make_rec(flip_cells(matrix, 42))
    track = identity.evaluate(_obs(TrackingState.TRACK, rec, validation=_ok()))
    lost = identity.evaluate(
        _obs(TrackingState.LOST, rec, validation=_fail(), tracking_valid=False)
    )
    assert 0.60 <= track.score_a < 0.70
    assert track.label is IdentityLabel.UNCERTAIN
    assert lost.label is IdentityLabel.DIFFERENT


def test_unknown_and_blank_cells_are_not_letter_disagreements():
    matrix = make_matrix()
    identity = _lock_matrix(matrix, (0, False))
    blanks = {(0, 0), (0, 1), (1, 0)}
    rec = make_rec(matrix, blanks=blanks)
    decision = identity.evaluate(_obs(TrackingState.TRACK, rec))
    assert decision.label is IdentityLabel.SAME
    assert decision.score_a == 0.0
    assert decision.comparable_cells == 64 - 3


def test_size_only_same_dimensions_without_letters_is_uncertain():
    matrix = make_matrix()
    identity = _lock_matrix(matrix, (0, False))
    decision = identity.evaluate(
        IdentityObservation(
            state=TrackingState.TRACK,
            recognition=None,
            validation=_ok(),
            grid=_stub_grid(8, 8),
        )
    )
    assert decision.label is IdentityLabel.UNCERTAIN
    assert decision.score_a is None


def test_apply_in_search_does_not_mutate_fsm_or_voter():
    matrix = make_matrix()
    voter = _seed_voter(matrix)
    identity = _identity()
    identity.lock_from_voter(voter)
    fsm = TrackingStateMachine(lock_confirmations=1)
    before = _voter_key(voter)
    rec = make_rec(make_matrix(12, 12))
    decision = identity.evaluate(_obs(TrackingState.TRACK, rec))
    assert decision.label is IdentityLabel.DIFFERENT
    result = apply_identity_decision(decision, fsm, voter, identity)
    assert result is None
    assert fsm.state is TrackingState.SEARCH
    after = _voter_key(voter)
    assert after[0] == before[0]
    np.testing.assert_array_equal(after[2], before[2])
    assert identity.rows == 8


def test_lost_same_without_tracking_valid_does_not_fabricate_recovery():
    matrix = make_matrix()
    voter = _seed_voter(matrix)
    identity = _identity()
    identity.lock_from_voter(voter)
    fsm = TrackingStateMachine(lock_confirmations=1, lost_timeout_frames=15)
    _to_lost(fsm)
    rec = make_rec(matrix)
    decision = identity.evaluate(
        _obs(TrackingState.LOST, rec, validation=_fail(), tracking_valid=False)
    )
    result = apply_identity_decision(decision, fsm, voter, identity)
    assert decision.label is IdentityLabel.SAME
    assert result is not None and result.accepted
    assert fsm.state is TrackingState.LOST
    assert fsm.lost_frame_count == 1
    assert voter.orientation == (0, False)


def test_missing_scores_are_none_not_zero():
    identity = _identity()
    rec = make_rec(make_matrix())
    decision = identity.evaluate(_obs(TrackingState.TRACK, rec))
    assert decision.label is IdentityLabel.UNCERTAIN
    assert decision.score_a is None
    assert decision.score_b is None
    assert decision.score_a != 0


def test_lock_from_voter_copies_stable_matrix_and_orientation():
    matrix = make_matrix()
    voter = _seed_voter(matrix, (2, True))
    identity = _identity()
    identity.lock_from_voter(voter)
    assert identity.orientation == (2, True)
    assert identity.rows == 8
    np.testing.assert_array_equal(identity.evaluate(_obs(TrackingState.TRACK, make_rec(matrix, rotation_deg=180, mirrored=True))).score_a, 0.0)
    voter.reset()
    rec = make_rec(matrix, rotation_deg=180, mirrored=True)
    assert identity.evaluate(_obs(TrackingState.TRACK, rec)).label is IdentityLabel.SAME


def test_decision_exposes_required_diagnostics():
    matrix = make_matrix()
    identity = _lock_matrix(matrix, (0, False))
    rec = make_rec(matrix)
    decision = identity.evaluate(_obs(TrackingState.TRACK, rec, tracking_valid=True))
    assert isinstance(decision, IdentityDecision)
    assert decision.label is IdentityLabel.SAME
    assert decision.score_a == 0.0
    assert decision.score_b == 0.0
    assert decision.comparable_cells == 64
    assert decision.blank_fraction == 0.0
    assert decision.reason
    assert decision.rows == 8
    assert decision.cols == 8
    assert decision.tracking_valid is True
