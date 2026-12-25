"""Task 7.6-7.7: the whole application on a video file, T1 to T4."""
from __future__ import annotations

from collections import namedtuple

import cv2
import numpy as np
import pytest

from ar_wordsearch.main import AppSession, run
from ar_wordsearch.tracking import TrackingState
from ar_wordsearch.video.live_loop import LiveLoop
from ar_wordsearch.video.video_source import VideoSource
from tests.synthetic import render_scene

N, W, H = 10, 1280, 720
S = TrackingState
Step = namedtuple("Step", "phase result grid quad")


def _scene(seed):
    frame, truth = render_scene(n=N, W=W, H=H, scale=0.8, seed=seed)
    return frame, truth["inner_quad"].astype(np.float32)


def _move(frame, quad, dx=0.0, angle=0.0, zoom=1.0):
    cx, cy = quad.mean(axis=0)
    h = np.vstack([cv2.getRotationMatrix2D((float(cx), float(cy)), -angle, zoom), [0, 0, 1]])
    h[0, 2] += dx
    view = cv2.warpPerspective(frame, h, (W, H), borderMode=cv2.BORDER_REPLICATE)
    return view, cv2.perspectiveTransform(quad[None], h)[0]


def _hand(frame, quad, cover):
    tl, tr, br, bl = quad
    area = np.array([tl, tl + cover * (tr - tl), bl + cover * (br - bl), bl])
    skin = np.random.default_rng(0).normal(0, 1, frame.shape)
    skin = np.clip(cv2.GaussianBlur(skin, (0, 0), 3) * 280 + (110, 140, 190), 0, 255)
    mask = cv2.fillConvexPoly(np.zeros((H, W), np.uint8), np.int32(area), 255)
    out = frame.copy()
    out[mask > 0] = skin.astype(np.uint8)[mask > 0]
    return out


def _story():
    """(phase, frame, true letter-area corners or None) for every video frame."""
    paper, quad = _scene(3)
    other, other_quad = _scene(4)
    empty = cv2.GaussianBlur(np.random.default_rng(1).integers(90, 160, (H, W, 3), np.uint8), (0, 0), 4)
    for _ in range(5):
        yield "empty", empty, None
    for _ in range(25):
        yield "still", paper, quad
    for i in range(1, 21):
        view, q = _move(paper, quad, dx=5 * i, angle=1.5 * i)
        yield "moving", view, q
    for i in range(15):
        yield "hand", _hand(view, q, 0.25 * min(1.0, (i + 1) / 8)), q
    for _ in range(4):
        yield "blur", cv2.blur(view, (15, 1)), q
    for _ in range(3):
        yield "sharp again", view, q
    for _ in range(6):
        yield "hidden", empty, None
    back, back_quad = _move(paper, quad, dx=-60, angle=90, zoom=0.75)
    for _ in range(20):
        yield "back turned", back, back_quad
    for _ in range(35):
        yield "other paper", other, other_quad
    for _ in range(25):
        yield "gone", empty, None


@pytest.fixture(scope="module")
def story(tmp_path_factory):
    """Write the story to a compressed video and play it through the app."""
    path = str(tmp_path_factory.mktemp("video") / "story.avi")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 15, (W, H))
    truth = []
    for phase, frame, quad in _story():
        writer.write(frame)
        truth.append((phase, quad))
    writer.release()

    steps, session = [], AppSession()
    session.words = ()

    def on_frame(state):
        session.on_frame(state)
        phase, quad = truth[len(steps)]
        steps.append(Step(phase, session.result, state.extra["grid"], quad))

    LiveLoop(VideoSource(path), on_frame=on_frame).run(display=False)
    assert len(steps) == len(truth)
    return steps


def _phase(story, name):
    return [s for s in story if s.phase == name]


def _states(steps):
    return {s.result.state for s in steps}


def _letters(step):
    return step.result.recognition.matrix


def test_states_follow_the_story(story):
    assert _states(_phase(story, "empty")) == {S.SEARCH}
    still = [s.result.state for s in _phase(story, "still")]
    order = [a for i, a in enumerate(still) if i == 0 or still[i - 1] is not a]
    assert order[-3:] == [S.LOCK, S.READ, S.TRACK]
    for phase in ("moving", "hand", "blur", "sharp again"):
        assert _states(_phase(story, phase)) == {S.TRACK}, phase
    assert _states(_phase(story, "hidden")) == {S.LOST}
    assert _phase(story, "back turned")[-1].result.state is S.TRACK
    assert _phase(story, "other paper")[-1].result.state is S.TRACK
    assert _phase(story, "gone")[0].result.state is S.LOST
    assert _phase(story, "gone")[-1].result.state is S.SEARCH


def test_grid_stays_on_the_letters_whenever_it_is_drawn(story):
    checked = 0
    for s in story:
        if s.quad is None or s.result.state is not S.TRACK:
            continue
        # A turned paper is detected with its corners in another order.
        error = min(
            np.linalg.norm(s.grid.corners - np.roll(s.quad, k, axis=0), axis=1).max()
            for k in range(4)
        )
        assert error < 3.0, (s.phase, s.result.reason)
        checked += 1
    assert checked > 80


def test_nothing_is_drawn_while_the_paper_is_missing(story):
    assert all(s.grid is None for s in _phase(story, "hidden") + _phase(story, "empty"))
    assert _phase(story, "gone")[-1].grid is None


def test_detection_and_reading_are_rare(story):
    busy = _phase(story, "moving") + _phase(story, "hand") + _phase(story, "blur")
    assert not any(s.result.did_full_detect for s in busy)
    assert not any(s.result.did_recognition for s in _phase(story, "blur"))
    # The still scene from its first sharp frame on, start-up included.
    still = [s for s in _phase(story, "still") if s.result.state is not S.SEARCH]
    assert np.mean([s.result.did_full_detect for s in still]) <= 0.20


def test_letters_survive_hand_blur_and_loss_but_not_another_paper(story):
    first = _letters(_phase(story, "still")[-1])
    assert (_letters(_phase(story, "sharp again")[-1]) == first).mean() >= 0.97
    back = _phase(story, "back turned")
    assert (_letters(back[-1]) == first).mean() >= 0.97
    assert back[-1].result.stats.n_recover == 1
    assert S.SEARCH not in _states(back)
    assert (_letters(_phase(story, "other paper")[-1]) == first).mean() < 0.3


# --- the R key and the command line ---


class _Still:
    """The same frame over and over."""

    def __init__(self, frame, n):
        self.frame, self.n = frame, n

    def read(self):
        self.n -= 1
        return self.frame if self.n >= 0 else None

    def release(self):
        pass


def test_r_key_reads_again_from_scratch_and_opens_the_t3_window(capsys):
    session = AppSession()
    loop = LiveLoop(_Still(_scene(3)[0], 12), on_frame=session.on_frame)
    loop.run(display=False)
    assert session.result.state is S.TRACK
    assert session.t3_view is None
    assert capsys.readouterr().out.count("T3 RESULT") == 1

    session.on_key(ord("r"), loop.last_state)
    loop.source = _Still(_scene(3)[0], 12)
    loop.run(display=False, max_frames=1)
    assert session.result.state is S.LOCK
    loop.run(display=False)
    assert session.result.state is S.TRACK
    assert session.t3_view is not None
    assert capsys.readouterr().out.count("T3 RESULT") == 1


def test_run_shows_state_on_the_frame(tmp_path):
    path = str(tmp_path / "still.avi")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 15, (W, H))
    for _ in range(12):
        writer.write(_scene(3)[0])
    writer.release()
    loop = run(source=path, snapshot_dir=str(tmp_path), display=False)
    lines = [text for text, _ in loop.last_state.extra["status_lines"]]
    assert "State: TRACK" in lines
    assert any(t.startswith("Full Detection: ") for t in lines)
