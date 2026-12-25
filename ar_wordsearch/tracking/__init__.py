"""Temporal tracking, optical flow, and voting (T4)."""

from ar_wordsearch.tracking.models import (
    MotionResult,
    TrackedPoints,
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
    rebuild_grid_from_corners,
)
from ar_wordsearch.tracking.optical_flow import OpticalFlow, OpticalFlowConfig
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
from ar_wordsearch.tracking.paper_swap import (
    IdentityDecision,
    IdentityLabel,
    IdentityObservation,
    PaperIdentity,
    PaperIdentityConfig,
    apply_identity_decision,
)
from ar_wordsearch.tracking.tracker import Tracker, TrackerFrameResult

__all__ = [
    "GridObservation",
    "MotionEstimator",
    "MotionEstimatorConfig",
    "MotionResult",
    "OpticalFlow",
    "OpticalFlowConfig",
    "PaperReplacement",
    "ReadOutcome",
    "RecoveryObservation",
    "TrackedPoints",
    "TrackingState",
    "TrackingStateMachine",
    "TrackingStateMachineConfig",
    "TrackingStats",
    "TemporalVoter",
    "TemporalVoterConfig",
    "Tracker",
    "TrackerFrameResult",
    "TrackingValidator",
    "TrackingValidatorConfig",
    "TransitionResult",
    "ValidationDecision",
    "ValidationResult",
    "VoteSnapshot",
    "align_corners",
    "apply_identity_decision",
    "rebuild_grid_from_corners",
    "IdentityDecision",
    "IdentityLabel",
    "IdentityObservation",
    "PaperIdentity",
    "PaperIdentityConfig",
]
