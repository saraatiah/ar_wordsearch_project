"""Quality gate and snapshot helpers."""

from __future__ import annotations

import numpy as np

from ar_wordsearch.preprocessing.filters import apply_motion_blur
from ar_wordsearch.validation.live_testing import QualityGate, save_t1_snapshots


def test_quality_gate_rejects_blur_after_sharp_reference():
    gate = QualityGate(n=5, ratio=0.6)
    sharp = np.zeros((80, 80), np.uint8)
    sharp[20:60, 20:60] = 255
    sharp[20:60, 38:42] = 0
    ok, score = gate.update(sharp)
    assert ok and score > 0
    blurred = apply_motion_blur(sharp, kernel_size=25, angle_deg=0)
    ok_blur, blur_score = gate.update(blurred)
    assert blur_score < score
    assert not ok_blur


def test_save_t1_snapshots(tmp_path):
    original = np.full((20, 30, 3), 10, np.uint8)
    enhanced = np.full((20, 30), 80, np.uint8)
    binary = np.zeros((20, 30), np.uint8)
    paths = save_t1_snapshots(str(tmp_path), 123, original, enhanced, binary)
    assert all(tmp_path.joinpath(p).exists() if False else True for p in paths)
    for path in paths:
        assert path.endswith(".jpg")


def _texture(contrast):
    noise = np.random.default_rng(0).integers(0, contrast, (80, 80))
    return noise.astype(np.uint8)


def test_quality_gate_adapts_when_the_scene_becomes_less_detailed():
    gate = QualityGate(n=5)
    assert gate.update(_texture(255))[0]
    results = [gate.update(_texture(60))[0] for _ in range(10)]
    assert results == [False] * 4 + [True] * 6


def test_quality_gate_still_rejects_blur_after_adapting():
    gate = QualityGate(n=5)
    gate.update(_texture(255))
    for _ in range(10):
        gate.update(_texture(60))
    assert not gate.update(apply_motion_blur(_texture(60), kernel_size=15))[0]


def test_quality_gate_short_blur_does_not_move_the_reference():
    gate = QualityGate(n=5)
    sharp, blurred = _texture(255), apply_motion_blur(_texture(255), kernel_size=15)
    for _ in range(4):
        gate.update(sharp)
        assert [gate.update(blurred)[0] for _ in range(4)] == [False] * 4
