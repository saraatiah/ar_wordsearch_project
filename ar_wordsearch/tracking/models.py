"""T4 tracking data contracts (types only; no optical flow or FSM logic)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import numpy as np

from ar_wordsearch.grid.detection import GridResult


class TrackingState(str, Enum):
    SEARCH = "SEARCH"
    LOCK = "LOCK"
    READ = "READ"
    TRACK = "TRACK"
    LOST = "LOST"


class ValidationDecision(str, Enum):
    OK = "ok"
    HOLD = "hold"
    FAIL = "fail"


def _empty_points() -> np.ndarray:
    return np.zeros((0, 2), np.float32)


def _empty_u8() -> np.ndarray:
    return np.zeros((0,), np.uint8)


def _empty_f32() -> np.ndarray:
    return np.zeros((0,), np.float32)


def _empty_bool() -> np.ndarray:
    return np.zeros((0,), bool)


def _identity_h() -> np.ndarray:
    return np.eye(3, dtype=np.float64)


def _empty_quad() -> np.ndarray:
    return np.zeros((4, 2), np.float32)


def _empty_matrix() -> np.ndarray:
    return np.empty((0, 0), dtype="<U1")


def _empty_conf_map() -> np.ndarray:
    return np.empty((0, 0), np.float32)


@dataclass
class TrackedPoints:
    prev: np.ndarray = field(default_factory=_empty_points)
    curr: np.ndarray = field(default_factory=_empty_points)
    status: np.ndarray = field(default_factory=_empty_u8)
    err: np.ndarray = field(default_factory=_empty_f32)
    fb_err: np.ndarray = field(default_factory=_empty_f32)
    inlier_mask: np.ndarray = field(default_factory=_empty_bool)


@dataclass
class MotionResult:
    H_delta: np.ndarray = field(default_factory=_identity_h)
    inliers: np.ndarray = field(default_factory=_empty_bool)
    reproj_median: float = 0.0
    corners: np.ndarray = field(default_factory=_empty_quad)
    outer_corners: np.ndarray = field(default_factory=_empty_quad)
    grid: Optional[GridResult] = None


@dataclass
class ValidationResult:
    decision: ValidationDecision = ValidationDecision.FAIL
    n_points: int = 0
    n_inliers: int = 0
    inlier_ratio: float = 0.0
    reproj_median: float = 0.0
    spread: float = 0.0
    motion_px: float = 0.0
    reason: str = ""
    # Geometric tracking quality in [0, 1]. 0 means no usable pose/quality;
    # 1 is saturated inlier-count/ratio/reproj/spread. Independent of blur
    # (blur changes `decision` to hold). Added in Task 4; default 0.0 keeps
    # the Task 0 fail-closed contract.
    confidence: float = 0.0


@dataclass
class VoteSnapshot:
    matrix: np.ndarray = field(default_factory=_empty_matrix)
    confidence_map: np.ndarray = field(default_factory=_empty_conf_map)
    n_frames: int = 0
    changed: bool = False
    # Cells whose stable letter changed on the ingest that produced this
    # snapshot. Empty when ``changed`` is False. Added in Task 5; default
    # () keeps the Task 0 contract.
    changed_cells: tuple = ()


@dataclass
class TrackingStats:
    n_frames: int = 0
    # Sharp frames handled while a paper is held (every state but SEARCH), and
    # how many of those ran full detection. T4 asks for at most 20%.
    n_eligible_stable: int = 0
    n_full_detect_eligible: int = 0
    n_recognitions: int = 0
    n_track_fail: int = 0
    n_recover: int = 0
    # Totals in milliseconds, summed over all frames that ran the stage.
    # ``motion_ms`` covers everything after optical flow: estimation, validation,
    # and refinement.
    of_ms: float = 0.0
    motion_ms: float = 0.0
    detect_ms: float = 0.0
    read_ms: float = 0.0
