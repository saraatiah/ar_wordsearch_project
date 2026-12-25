"""T1: live loop timings, pause/snapshot keys, and headless processing."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ar_wordsearch.main import AppSession
from ar_wordsearch.video.live_loop import DEBUG_WINDOWS, LiveLoop
from ar_wordsearch.video.video_source import VideoSource

SAMPLES = Path(__file__).resolve().parent.parent / "data" / "samples"


def test_process_frame_returns_pipeline_outputs():
    image = cv2.imread(str(next(SAMPLES.glob("*.png"))))
    assert image is not None
    source = VideoSource(str(next(SAMPLES.glob("*.png"))))
    loop = LiveLoop(source, snapshot_dir="snapshots")
    state = loop.process_frame(image)
    source.release()
    assert "gray_enhanced" in state.preprocess
    assert "binary" in state.preprocess
    assert "small_gray" in state.preprocess
    assert state.preprocess_ms > 0
    assert state.sharpness >= 0
    display = loop.draw_status(state)
    assert display.shape == image.shape


def test_headless_loop_over_image_folder(tmp_path):
    source = VideoSource(str(SAMPLES))
    loop = LiveLoop(source, snapshot_dir=str(tmp_path))
    loop.run(max_frames=2, display=False)
    assert loop.last_state is not None
    assert loop.last_state.preprocess["binary"].ndim == 2


def test_snapshot_writes_three_files(tmp_path):
    image = np.full((80, 120, 3), 180, np.uint8)
    source = VideoSource(str(SAMPLES))
    loop = LiveLoop(source, snapshot_dir=str(tmp_path))
    state = loop.process_frame(image)
    loop.save_snapshot(state)
    source.release()
    written = list(tmp_path.glob("*.jpg"))
    names = {p.name.split("_")[0] for p in written}
    assert names == {"original", "enhanced", "binary"}


def _shown_windows(monkeypatch, keys, debug=False):
    """Run over the samples with a fake GUI; return window names per frame."""
    frames = []
    keys = iter(keys)

    def wait_key(_ms):
        frames.append(set(shown))
        shown.clear()
        return next(keys, 255)

    shown = set()
    monkeypatch.setattr(cv2, "imshow", lambda name, image: shown.add(name))
    monkeypatch.setattr(cv2, "waitKey", wait_key)
    monkeypatch.setattr(cv2, "destroyWindow", lambda name: None)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
    loop = LiveLoop(VideoSource(str(SAMPLES)), on_frame=AppSession().on_frame, debug=debug)
    loop.run(max_frames=2)
    return frames


def test_only_the_main_window_is_shown_by_default(monkeypatch):
    assert _shown_windows(monkeypatch, []) == [{"Original Frame"}] * 2


def test_debug_flag_and_key_control_the_extra_windows(monkeypatch):
    first, second = _shown_windows(monkeypatch, [ord("d")], debug=True)
    assert first == {"Original Frame", "Warped Grid (T2)", *DEBUG_WINDOWS}
    assert second == {"Original Frame"}
