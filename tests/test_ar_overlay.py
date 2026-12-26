"""T5: overlay layer, projection, smoothing, occlusion, status bar, and keys."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from ar_wordsearch.grid.detection import GridDetector
from ar_wordsearch.main import AppSession, build_parser
from ar_wordsearch.recognition.letter_reader import LetterReader
from ar_wordsearch.search.word_search import Placement, WordResult, search_words
from ar_wordsearch.tracking import TrackingState
from ar_wordsearch.tracking.occlusion import OcclusionDetector
from ar_wordsearch.tracking.pose_smoother import PoseSmoother
from ar_wordsearch.video.live_loop import LiveLoop
from ar_wordsearch.video.video_source import VideoSource
from ar_wordsearch.visualization import ar_overlay
from ar_wordsearch.visualization.ar_overlay import (
    WORD_COLORS,
    OverlayLayer,
    word_colors,
    word_strokes,
)
from ar_wordsearch.visualization.status_bar import NOT_FOUND_COLOR, draw_status_bar
from tests.synthetic import LETTERS, render_scene

N = 10


def _letters(seed):
    rng = np.random.default_rng(seed)  # The same draws as in make_paper.
    return np.array([[LETTERS[rng.integers(26)] for _ in range(N)] for _ in range(N)])


def _words(seed):
    m = _letters(seed)
    row = "".join(m[2, 1:7])
    column = "".join(m[3:9, 8])
    diagonal = "".join(m[i, i] for i in range(9, 3, -1))
    return [row, column, diagonal, "ZZQZZQZZ"]


# Upright cells of those words, in order.
CELLS = [
    [(2, c) for c in range(1, 7)],
    [(r, 8) for r in range(3, 9)],
    [(i, i) for i in range(9, 3, -1)],
]


@pytest.fixture(scope="module")
def reader():
    return LetterReader()


def _read(reader, seed=3, **kw):
    frame, truth = render_scene(n=N, scale=0.95, seed=seed, **kw)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    grid = GridDetector().detect(gray)
    words = _words(seed)
    rec = reader.read_grid(grid, words)
    return frame, gray, truth, grid, rec, search_words(words, rec)


@pytest.fixture(scope="module")
def scene(reader):
    return _read(reader)


def _project(frame, grid, rec, words, hidden=None):
    layer = OverlayLayer()
    layer.update(grid, word_strokes(rec, words), hidden)
    return layer.project(frame.copy(), grid.H_inv)


# --- overlay and projection ---


@pytest.mark.parametrize("angle,tilt", [(0, 0), (90, 0), (180, 0.15), (215, 0.2), (300, 0)])
def test_lines_cover_exactly_the_word_cells(reader, angle, tilt):
    frame, _, truth, grid, rec, words = _read(reader, angle=angle, tilt=tilt)
    assert [w.found for w in words] == [True, True, True, False]
    changed = np.abs(_project(frame, grid, rec, words).astype(int) - frame).max(axis=2) > 8
    on_word = np.zeros((N, N), bool)
    for cells in CELLS:
        for r, c in cells:
            on_word[r, c] = True
    for r in range(N):
        for c in range(N):
            x, y = np.round(truth["centers"][r, c]).astype(int)
            share = changed[y - 1:y + 2, x - 1:x + 2].mean()
            assert share > 0.5 if on_word[r, c] else share == 0, (r, c)


def test_each_word_has_its_own_transparent_color(scene):
    frame, _, truth, grid, rec, words = scene
    out = _project(frame, grid, rec, words)
    for i, cells in enumerate(CELLS):
        # Between two letters there is only paper under the line.
        a, b = truth["centers"][cells[0]], truth["centers"][cells[1]]
        x, y = np.round((a + b) / 2).astype(int)
        expected = (np.float32(frame[y, x]) + WORD_COLORS[i]) / 2
        assert np.abs(out[y, x] - expected).max() < 12


def test_canvas_is_redrawn_only_when_something_changed(scene):
    _, _, _, grid, rec, words = scene
    layer, strokes = OverlayLayer(), word_strokes(rec, words)
    for _ in range(5):
        layer.update(grid, strokes, np.zeros((N, N), bool))
    assert layer.n_redraws == 1
    hidden = np.zeros((N, N), bool)
    hidden[2, 2] = True
    layer.update(grid, strokes, hidden)
    layer.update(grid, strokes[:1], hidden)
    assert layer.n_redraws == 3


def test_covered_cells_do_not_draw_the_lines_again(scene, monkeypatch):
    _, _, _, grid, rec, words = scene
    calls, draw = [], ar_overlay._draw_strokes
    monkeypatch.setattr(ar_overlay, "_draw_strokes", lambda *a: calls.append(1) or draw(*a))
    layer, strokes = OverlayLayer(), word_strokes(rec, words)
    for i in range(4):
        hidden = np.zeros((N, N), bool)
        hidden[i, :] = True
        layer.update(grid, strokes, hidden)
    assert len(calls) == 1
    # Cells covered earlier must have their line back.
    fresh = OverlayLayer()
    fresh.update(grid, strokes, hidden)
    assert np.array_equal(layer._canvas, fresh._canvas)
    layer.update(grid, strokes[:1], hidden)
    assert len(calls) == 3


def test_hidden_cells_get_no_line(scene):
    frame, _, truth, grid, rec, words = scene
    hidden = np.zeros((N, N), bool)
    hidden[tuple(rec.warped_index[2, 3])] = True
    out = _project(frame, grid, rec, words, hidden)
    for cell, drawn in (((2, 3), False), ((2, 1), True), ((2, 5), True)):
        x, y = np.round(truth["centers"][cell]).astype(int)
        patch = (slice(y - 3, y + 4), slice(x - 3, x + 4))
        assert (out[patch] != frame[patch]).any() == drawn


def test_bent_paper_line_follows_the_bend(scene):
    """The canvas is bent once; projecting it must land on ``grid.centers``."""
    from dataclasses import replace

    from ar_wordsearch.grid.detection import cell_centers

    _, _, _, grid, rec, words = scene
    bend = np.zeros((10, 2))
    bend[0], bend[4:7, 1] = (0.0, 0.5), (0.2, 0.0, 0.0)
    bend[7, 1] = -0.6
    centers = cell_centers(grid.H_inv, N, N, grid.cell_size, bend)
    bent = replace(grid, bend=bend, centers=centers)
    assert np.linalg.norm(centers - grid.centers, axis=2).max() > 10
    black = np.zeros((720, 1280, 3), np.uint8)
    out = _project(black, bent, rec, words[:1])
    for r, c in CELLS[0]:
        x, y = np.round(bent.centers[tuple(rec.warped_index[r, c])]).astype(int)
        # The line is as thick above the centre as below it.
        column = np.flatnonzero(out[:, x].max(axis=1) > 30)
        assert abs(column.mean() - y) < 2.5, (r, c)


def test_nothing_found_or_paper_outside_the_frame_changes_nothing(scene):
    frame, _, _, grid, rec, words = scene
    assert (_project(frame, grid, rec, words[3:]) == frame).all()
    layer = OverlayLayer()
    layer.update(grid, word_strokes(rec, words))
    away = np.array([[1, 0, 5000], [0, 1, 0], [0, 0, 1.0]]) @ grid.H_inv
    assert (layer.project(frame.copy(), away) == frame).all()


# --- smoothing ---


class _Pose:
    rows = cols = N
    cell_size = 64

    def __init__(self, corners):
        self.corners = np.float32(corners)


SQUARE = np.float64([[400, 100], [900, 100], [900, 600], [400, 600]])


def test_smoothing_calms_a_still_paper():
    rng = np.random.default_rng(0)
    smoother, raw, smooth = PoseSmoother(), [], []
    for _ in range(200):
        corners = SQUARE + rng.normal(0, 0.3, (4, 2))
        smoother.update(_Pose(corners))
        raw.append(corners)
        smooth.append(smoother.corners)
    shake = [np.abs(np.diff(x[20:], axis=0)).mean() for x in (raw, smooth)]
    assert shake[1] < 0.5 * shake[0]


@pytest.mark.parametrize("speed", [0.2, 1, 2, 5, 40])
def test_smoothing_never_lags_more_than_its_limit(speed):
    smoother = PoseSmoother()
    for i in range(60):
        corners = SQUARE + [speed * i, 0]
        h = smoother.update(_Pose(corners))
        lag = np.linalg.norm(smoother.corners - corners, axis=1).max()
        assert lag <= 0.85 * 3.0 / 4 + 1e-6
    drawn = cv2.perspectiveTransform(np.float32([[[-0.5, -0.5]]]), h)[0, 0]
    assert np.allclose(drawn, smoother.corners[0], atol=0.01)


# --- occlusion ---


def _cover(gray, grid, cells):
    out = gray.copy()
    cs = grid.cell_size
    for r, c in cells:
        quad = grid.warp_to_image(
            [[c * cs, r * cs], [(c + 1) * cs, r * cs], [(c + 1) * cs, (r + 1) * cs], [c * cs, (r + 1) * cs]]
        )
        cv2.fillConvexPoly(out, np.int32(np.round(quad)), 150)
    return out


def test_covered_cells_are_found_and_come_back(scene, reader):
    _, gray, _, grid, rec, _ = scene
    detector = OcclusionDetector(reader)
    assert not detector.update(grid, grid.warped, rec).any()
    cells = [(r, c) for r in range(3, 8) for c in range(2, 7)]  # 25%
    hidden = detector.update(grid, grid.warp_gray(_cover(gray, grid, cells)), rec)
    assert sorted(map(tuple, np.argwhere(hidden))) == cells
    shown = [not detector.update(grid, grid.warped, rec).any() for _ in range(4)]
    assert shown[0] is False and shown[-1] is True


def test_shadow_and_blur_do_not_count_as_cover(scene, reader):
    _, gray, _, grid, rec, _ = scene
    detector = OcclusionDetector(reader)
    detector.update(grid, grid.warped, rec)
    half = gray.copy()
    half[:, :640] = (half[:, :640] * 0.5).astype(np.uint8)
    hidden = detector.update(grid, grid.warp_gray(half), rec)
    assert hidden.sum() <= 10  # Only cells on the hard edge itself may be cut.
    detector.reset()
    detector.update(grid, grid.warped, rec)
    assert not detector.update(grid, grid.warp_gray(cv2.blur(gray, (9, 1))), rec).any()


def test_letters_moved_by_a_changed_bend_are_not_covered(scene, reader):
    _, gray, _, grid, rec, _ = scene
    detector = OcclusionDetector(reader)
    detector.update(grid, grid.warped, rec)
    # The top left corner of the paper bends: up to a quarter of a cell there.
    cs, size = grid.cell_size, N * grid.cell_size
    x, y = np.meshgrid(np.arange(size, dtype=np.float32), np.arange(size, dtype=np.float32))
    shift = 0.25 * cs * np.clip(2 - 3 * (x + y) / size, 0, 1)

    def bend(warped):
        return cv2.remap(warped, x + shift, y + shift, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    assert not detector.update(grid, bend(grid.warped), rec).any()
    cells = [(r, c) for r in range(1, 4) for c in range(1, 4)]
    covered = bend(grid.warp_gray(_cover(gray, grid, [(r, c) for r in range(5) for c in range(5)])))
    hidden = detector.update(grid, covered, rec)
    assert all(hidden[cell] for cell in cells)


def test_wrong_pose_hides_everything(scene, reader):
    _, _, _, grid, rec, _ = scene
    detector = OcclusionDetector(reader)
    detector.update(grid, grid.warped, rec)
    assert detector.update(grid, np.roll(grid.warped, 32, axis=1), rec).all()


def test_cell_covered_during_the_first_view_is_shown_later(scene, reader):
    _, gray, _, grid, rec, _ = scene
    detector = OcclusionDetector(reader)
    detector.update(grid, grid.warp_gray(_cover(gray, grid, [(2, 3)])), rec)
    assert detector.update(grid, grid.warped, rec)[2, 3]
    for _ in range(16):
        hidden = detector.update(grid, grid.warped, rec)
    assert not hidden.any()


# --- status bar ---


def test_status_bar_shows_words_in_their_colors():
    words = [
        WordResult("CAMERA", "found", [Placement((0, 0), "E", [(0, 0), (0, 1)])]),
        WordResult("ROBOT", "not_found"),
        WordResult("PIXEL", "found_with_doubt", [Placement((1, 0), "E", [(1, 0), (1, 1)])]),
    ]
    frame = np.full((720, 1280, 3), 200, np.uint8)
    draw_status_bar(frame, "TRACK", (0, 255, 0), 21.4, words)
    bar = frame[:30].reshape(-1, 3)
    colors = word_colors(words)
    for color in (colors["CAMERA"], colors["PIXEL"], NOT_FOUND_COLOR, (0, 255, 0)):
        assert (bar == color).all(axis=1).any()
    assert not (bar == colors["ROBOT"]).all(axis=1).any()
    assert (frame[40:] == 200).all()


def test_status_bar_wraps_ten_long_words():
    words = [WordResult("ABCDEFGHIJKLMNO" + c, "not_found") for c in "ABCDEFGHIJ"]
    frame = np.full((720, 1280, 3), 200, np.uint8)
    draw_status_bar(frame, "SEARCH", (0, 0, 255), 0, words)
    assert (frame[45] != 200).any() and (frame[200:] == 200).all()


# --- the whole application ---


class _Frames:
    def __init__(self, frames):
        self.frames = iter(frames)

    def read(self):
        return next(self.frames, None)

    def release(self):
        pass


def _play(frames, words):
    session = AppSession()
    session.words = words
    loop = LiveLoop(_Frames(frames), on_frame=session.on_frame)
    loop.run(display=False)
    return session, loop


def test_app_draws_lines_on_the_camera_frame_and_reset_clears_them():
    frame, truth = render_scene(n=N, scale=0.95, seed=3)
    session, loop = _play([frame] * 12, _words(3))
    assert session.result.state is TrackingState.TRACK
    x, y = np.round(truth["centers"][2, 1:3].mean(axis=0)).astype(int)
    assert np.abs(loop.last_state.extra["display"][y, x].astype(int) - frame[y, x]).max() > 30
    assert loop.last_state.extra["windows"]["Warped Grid (T2)"] is None
    drawn = loop.draw_status(loop.last_state)
    assert drawn.shape == frame.shape and (drawn[:20] != frame[:20]).any()

    session.on_key(ord("c"), loop.last_state)
    state = loop.process_frame(np.full_like(frame, 128))
    assert session.result.state is TrackingState.SEARCH
    assert session.result.stats.n_frames == 1
    assert (state.extra["display"] == 128).all()


def test_mirror_option_turns_a_mirrored_camera_back(tmp_path):
    assert build_parser().parse_args(["--mirror"]).mirror
    assert not build_parser().parse_args([]).mirror
    frame, _ = render_scene(n=N, scale=0.95, seed=3)
    path = str(tmp_path / "mirrored.png")
    cv2.imwrite(path, cv2.flip(frame, 1))
    assert (VideoSource(path, mirror=True).read() == frame).all()
    assert (VideoSource(path).read() == cv2.flip(frame, 1)).all()
