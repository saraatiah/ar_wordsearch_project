"""Task 1 tracking state machine: deterministic transitions, no images/OpenCV."""
from __future__ import annotations

import pytest

from ar_wordsearch.tracking import (
    TrackingState,
    TrackingStateMachine,
    ValidationDecision,
    ValidationResult,
)
from ar_wordsearch.tracking.state_machine import (
    GridObservation,
    PaperReplacement,
    ReadOutcome,
    RecoveryObservation,
    TrackingStateMachineConfig,
)


def _fsm(**overrides) -> TrackingStateMachine:
    return TrackingStateMachine(**overrides)


def _grid(rows=10, cols=10, valid=True, motion=None) -> GridObservation:
    return GridObservation(valid=valid, rows=rows, cols=cols, corner_motion_px=motion)


def _to_lock(fsm: TrackingStateMachine, rows=10, cols=10) -> None:
    result = fsm.on_search_result(_grid(rows, cols))
    assert result.accepted
    assert fsm.state is TrackingState.LOCK


def _confirm(fsm: TrackingStateMachine, n: int, rows=10, cols=10, motion=None) -> None:
    for _ in range(n):
        fsm.on_lock_confirmation(_grid(rows, cols, motion=motion))


def _to_read(fsm: TrackingStateMachine, rows=10, cols=10) -> None:
    _to_lock(fsm, rows, cols)
    _confirm(fsm, fsm.config.lock_confirmations, rows, cols)
    assert fsm.state is TrackingState.READ


def _to_track(fsm: TrackingStateMachine, rows=10, cols=10) -> None:
    _to_read(fsm, rows, cols)
    result = fsm.on_read_result(ReadOutcome(success=True))
    assert result.accepted
    assert fsm.state is TrackingState.TRACK


def _to_lost(fsm: TrackingStateMachine, rows=10, cols=10) -> None:
    _to_track(fsm, rows, cols)
    result = fsm.on_track_validation(ValidationResult(decision=ValidationDecision.FAIL))
    assert result.accepted
    assert fsm.state is TrackingState.LOST


def test_initial_state_is_search():
    fsm = _fsm()
    assert fsm.state is TrackingState.SEARCH
    assert fsm.confirmation_count == 0
    assert fsm.lock_miss_count == 0
    assert fsm.read_fail_count == 0
    assert fsm.lost_frame_count == 0
    assert fsm.expected_rows is None
    assert fsm.expected_cols is None


def test_search_remains_search_when_no_grid_found():
    fsm = _fsm()
    result = fsm.on_search_result(_grid(valid=False, rows=0, cols=0))
    assert result.accepted
    assert not result.transitioned
    assert fsm.state is TrackingState.SEARCH
    result = fsm.on_search_result(_grid(valid=True, rows=0, cols=10))
    assert fsm.state is TrackingState.SEARCH
    assert result.reason


def test_search_transitions_to_lock_when_valid_grid_found():
    fsm = _fsm()
    result = fsm.on_search_result(_grid(8, 12))
    assert result.accepted
    assert result.transitioned
    assert result.previous_state is TrackingState.SEARCH
    assert fsm.state is TrackingState.LOCK
    assert fsm.expected_rows == 8
    assert fsm.expected_cols == 12
    assert fsm.confirmation_count == 0
    assert fsm.lock_miss_count == 0


def test_lock_requires_configured_consecutive_good_confirmations():
    fsm = _fsm(lock_confirmations=3)
    _to_lock(fsm)
    _confirm(fsm, 2)
    assert fsm.state is TrackingState.LOCK
    assert fsm.confirmation_count == 2
    result = fsm.on_lock_confirmation(_grid())
    assert result.transitioned
    assert fsm.state is TrackingState.READ
    assert fsm.confirmation_count == 0


def test_failed_confirmation_resets_the_counter():
    fsm = _fsm(lock_confirmations=3, lock_miss_limit=5)
    _to_lock(fsm)
    _confirm(fsm, 2)
    assert fsm.confirmation_count == 2
    result = fsm.on_lock_confirmation(_grid(valid=False, rows=0, cols=0))
    assert result.accepted
    assert fsm.state is TrackingState.LOCK
    assert fsm.confirmation_count == 0
    assert fsm.lock_miss_count == 1
    _confirm(fsm, 2)
    assert fsm.state is TrackingState.LOCK
    assert fsm.confirmation_count == 2
    fsm.on_lock_confirmation(_grid())
    assert fsm.state is TrackingState.READ


def test_dimension_changes_reset_confirmation_progress():
    fsm = _fsm(lock_confirmations=3)
    _to_lock(fsm, rows=10, cols=10)
    _confirm(fsm, 2, rows=10, cols=10)
    assert fsm.confirmation_count == 2
    result = fsm.on_lock_confirmation(_grid(rows=12, cols=10))
    assert result.accepted
    assert fsm.state is TrackingState.LOCK
    assert fsm.confirmation_count == 0
    assert fsm.expected_rows == 12
    assert fsm.expected_cols == 10
    _confirm(fsm, 2, rows=12, cols=10)
    assert fsm.state is TrackingState.LOCK
    fsm.on_lock_confirmation(_grid(rows=12, cols=10))
    assert fsm.state is TrackingState.READ


def test_corner_motion_beyond_threshold_prevents_confirmation():
    fsm = _fsm(lock_confirmations=2, corner_motion_threshold_px=8.0)
    _to_lock(fsm)
    result = fsm.on_lock_confirmation(_grid(motion=8.0))
    assert fsm.state is TrackingState.LOCK
    assert fsm.confirmation_count == 1
    result = fsm.on_lock_confirmation(_grid(motion=8.1))
    assert result.accepted
    assert fsm.state is TrackingState.LOCK
    assert fsm.confirmation_count == 0
    fsm.on_lock_confirmation(_grid(motion=None))
    fsm.on_lock_confirmation(_grid(motion=7.9))
    assert fsm.state is TrackingState.READ


def test_successful_read_transitions_to_track():
    fsm = _fsm(lock_confirmations=1)
    _to_read(fsm)
    result = fsm.on_read_result(ReadOutcome(success=True))
    assert result.accepted
    assert result.transitioned
    assert result.previous_state is TrackingState.READ
    assert fsm.state is TrackingState.TRACK
    assert fsm.read_fail_count == 0


def test_failed_read_follows_retry_policy():
    fsm = _fsm(lock_confirmations=1, read_retry_limit=2)
    _to_read(fsm, rows=9, cols=9)
    first = fsm.on_read_result(ReadOutcome(success=False, reason="low confidence"))
    assert first.accepted
    assert not first.transitioned
    assert fsm.state is TrackingState.READ
    assert fsm.read_fail_count == 1
    second = fsm.on_read_result(ReadOutcome(success=False))
    assert second.accepted
    assert second.transitioned
    assert fsm.state is TrackingState.LOCK
    assert fsm.confirmation_count == 0
    assert fsm.lock_miss_count == 0
    assert fsm.read_fail_count == 0
    assert fsm.expected_rows == 9
    assert fsm.expected_cols == 9


def test_failed_read_with_zero_retry_limit_returns_to_lock_immediately():
    fsm = _fsm(lock_confirmations=1, read_retry_limit=0)
    _to_read(fsm)
    result = fsm.on_read_result(ReadOutcome(success=False))
    assert result.transitioned
    assert fsm.state is TrackingState.LOCK


def test_tracking_validation_failure_transitions_to_lost():
    fsm = _fsm(lock_confirmations=1)
    _to_track(fsm)
    ok = fsm.on_track_validation(ValidationResult(decision=ValidationDecision.OK))
    assert ok.accepted and not ok.transitioned
    assert fsm.state is TrackingState.TRACK
    hold = fsm.on_track_validation(ValidationResult(decision=ValidationDecision.HOLD))
    assert hold.accepted and not hold.transitioned
    assert fsm.state is TrackingState.TRACK
    fail = fsm.on_track_validation(ValidationResult(decision=ValidationDecision.FAIL))
    assert fail.transitioned
    assert fsm.state is TrackingState.LOST
    assert fsm.lost_frame_count == 0


def test_paper_replacement_transitions_to_lock_and_resets_confirmation():
    fsm = _fsm(lock_confirmations=3)
    _to_track(fsm, rows=10, cols=10)
    result = fsm.on_paper_replaced(PaperReplacement(rows=8, cols=8))
    assert result.accepted
    assert result.transitioned
    assert fsm.state is TrackingState.LOCK
    assert fsm.confirmation_count == 0
    assert fsm.lock_miss_count == 0
    assert fsm.expected_rows == 8
    assert fsm.expected_cols == 8
    _confirm(fsm, 2, rows=8, cols=8)
    assert fsm.state is TrackingState.LOCK
    assert fsm.confirmation_count == 2


def test_same_paper_recovery_transitions_from_lost_to_track():
    fsm = _fsm(lock_confirmations=1)
    _to_lost(fsm)
    result = fsm.on_lost_recovery(
        RecoveryObservation(same_paper=True, tracking_valid=True, rows=10, cols=10)
    )
    assert result.accepted
    assert result.transitioned
    assert fsm.state is TrackingState.TRACK
    assert fsm.lost_frame_count == 0


def test_different_paper_recovery_transitions_from_lost_to_lock():
    fsm = _fsm(lock_confirmations=3)
    _to_lost(fsm, rows=10, cols=10)
    result = fsm.on_lost_recovery(
        RecoveryObservation(same_paper=False, tracking_valid=False, rows=12, cols=12)
    )
    assert result.accepted
    assert result.transitioned
    assert fsm.state is TrackingState.LOCK
    assert fsm.confirmation_count == 0
    assert fsm.lock_miss_count == 0
    assert fsm.expected_rows == 12
    assert fsm.expected_cols == 12


def test_lost_timeout_transitions_to_search_at_configured_frame_limit():
    fsm = _fsm(lock_confirmations=1, lost_timeout_frames=4)
    _to_lost(fsm)
    for frame in range(3):
        result = fsm.on_lost_recovery(RecoveryObservation())
        assert result.accepted
        assert fsm.state is TrackingState.LOST
        assert fsm.lost_frame_count == frame + 1
    same_untracked = fsm.on_lost_recovery(
        RecoveryObservation(same_paper=True, tracking_valid=False)
    )
    assert same_untracked.transitioned
    assert fsm.state is TrackingState.SEARCH
    assert fsm.lost_frame_count == 0
    assert fsm.expected_rows is None
    assert fsm.expected_cols is None


def test_lock_miss_limit_returns_to_search():
    fsm = _fsm(lock_confirmations=3, lock_miss_limit=3)
    _to_lock(fsm)
    _confirm(fsm, 2)
    fsm.on_lock_confirmation(_grid(valid=False))
    fsm.on_lock_confirmation(_grid(valid=False))
    assert fsm.state is TrackingState.LOCK
    result = fsm.on_lock_confirmation(_grid(valid=False))
    assert result.transitioned
    assert fsm.state is TrackingState.SEARCH
    assert fsm.confirmation_count == 0
    assert fsm.expected_rows is None


def test_invalid_event_state_combinations_are_rejected():
    cases = [
        ("search", lambda m: m.on_search_result(_grid(valid=False))),
        ("lock", lambda m: m.on_lock_confirmation(_grid())),
        ("read", lambda m: m.on_read_result(ReadOutcome(success=False))),
        ("track", lambda m: m.on_track_validation(
            ValidationResult(decision=ValidationDecision.OK)
        )),
        ("replace", lambda m: m.on_paper_replaced(PaperReplacement(8, 8))),
        ("lost", lambda m: m.on_lost_recovery(RecoveryObservation())),
    ]
    valid_for = {
        TrackingState.SEARCH: {"search"},
        TrackingState.LOCK: {"lock"},
        TrackingState.READ: {"read"},
        TrackingState.TRACK: {"track", "replace"},
        TrackingState.LOST: {"lost"},
    }

    fsm_by_state = {}
    fsm_by_state[TrackingState.SEARCH] = _fsm(lock_confirmations=1)
    fsm = _fsm(lock_confirmations=1)
    _to_lock(fsm)
    fsm_by_state[TrackingState.LOCK] = fsm
    fsm = _fsm(lock_confirmations=1)
    _to_read(fsm)
    fsm_by_state[TrackingState.READ] = fsm
    fsm = _fsm(lock_confirmations=1)
    _to_track(fsm)
    fsm_by_state[TrackingState.TRACK] = fsm
    fsm = _fsm(lock_confirmations=1)
    _to_lost(fsm)
    fsm_by_state[TrackingState.LOST] = fsm

    for state, machine in fsm_by_state.items():
        snapshot = (
            machine.state,
            machine.confirmation_count,
            machine.lock_miss_count,
            machine.read_fail_count,
            machine.lost_frame_count,
            machine.expected_rows,
            machine.expected_cols,
        )
        for name, fire in cases:
            if name in valid_for[state]:
                continue
            result = fire(machine)
            assert result.accepted is False, f"{name} should be rejected in {state}"
            assert result.state is state
            assert (
                machine.state,
                machine.confirmation_count,
                machine.lock_miss_count,
                machine.read_fail_count,
                machine.lost_frame_count,
                machine.expected_rows,
                machine.expected_cols,
            ) == snapshot


def test_rejected_read_success_does_not_enter_track_from_search():
    fsm = _fsm()
    result = fsm.on_read_result(ReadOutcome(success=True))
    assert not result.accepted
    assert fsm.state is TrackingState.SEARCH


def test_config_defaults_and_constructor_overrides():
    default = TrackingStateMachineConfig()
    assert default.lock_confirmations == 3
    assert default.lock_miss_limit == 5
    assert default.corner_motion_threshold_px == 8.0
    assert default.read_retry_limit == 2
    assert default.lost_timeout_frames == 15
    fsm = TrackingStateMachine(
        TrackingStateMachineConfig(lock_confirmations=4),
        lost_timeout_frames=9,
    )
    assert fsm.config.lock_confirmations == 4
    assert fsm.config.lost_timeout_frames == 9
    with pytest.raises(ValueError):
        TrackingStateMachineConfig(lock_confirmations=0)
    with pytest.raises(TypeError):
        TrackingStateMachine(not_a_field=1)


def test_same_paper_without_valid_tracking_does_not_recover():
    fsm = _fsm(lock_confirmations=1, lost_timeout_frames=15)
    _to_lost(fsm)
    result = fsm.on_lost_recovery(
        RecoveryObservation(same_paper=True, tracking_valid=False)
    )
    assert result.accepted
    assert fsm.state is TrackingState.LOST
    assert fsm.lost_frame_count == 1
    different_without_size = fsm.on_lost_recovery(
        RecoveryObservation(same_paper=False, tracking_valid=True, rows=0, cols=0)
    )
    assert fsm.state is TrackingState.LOST
    assert fsm.lost_frame_count == 2
    assert different_without_size.accepted
