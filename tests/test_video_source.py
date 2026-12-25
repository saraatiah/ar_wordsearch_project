"""T1: VideoSource reads camera, video files, and image folders through one interface."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from ar_wordsearch.video.video_source import VideoSource

SAMPLES = Path(__file__).resolve().parent.parent / "data" / "samples"


def test_image_folder_reads_sorted_frames():
    source = VideoSource(str(SAMPLES))
    frames = []
    while True:
        frame = source.read()
        if frame is None:
            break
        frames.append(frame)
    source.release()
    assert source.mode == "images"
    assert len(frames) >= 2
    assert all(frame.ndim == 3 for frame in frames)
    info = source.get_info()
    assert info["total_images"] == len(frames)
    assert info["current_image"] == len(frames)


def test_single_image_file():
    image_path = next(SAMPLES.glob("*.png"))
    source = VideoSource(str(image_path))
    frame = source.read()
    source.release()
    assert frame is not None
    assert source.read() is None


def test_missing_folder_raises():
    with pytest.raises(ValueError):
        VideoSource(str(SAMPLES / "does_not_exist"))


def test_video_file_roundtrip(tmp_path):
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    for i in range(5):
        writer.write(np.full((48, 64, 3), i * 40, np.uint8))
    writer.release()
    source = VideoSource(str(path))
    count = 0
    while source.read() is not None:
        count += 1
    source.release()
    assert source.mode == "video"
    assert count == 5


def test_unreadable_image_is_skipped(tmp_path, capsys):
    image = np.full((10, 12, 3), 90, np.uint8)
    cv2.imwrite(str(tmp_path / "a.png"), image)
    (tmp_path / "b.png").write_bytes(b"not an image")
    cv2.imwrite(str(tmp_path / "c.png"), image)
    source = VideoSource(str(tmp_path))
    assert source.read() is not None
    assert source.read() is not None
    assert source.read() is None
    assert "b.png" in capsys.readouterr().out


class FakeCamera:
    """A camera whose maximum size depends on the backend. No real device."""

    max_size = {}
    open_now = 0

    def __init__(self, index, backend):
        self.size = self.max_size.get(backend)
        self.want = {}
        if self.size:
            assert FakeCamera.open_now == 0, "camera opened twice"
            FakeCamera.open_now += 1

    def isOpened(self):
        return self.size is not None

    def set(self, prop, value):
        self.want[prop] = value

    def get(self, prop):
        if prop == cv2.CAP_PROP_FPS:
            return 30.0
        axis = 0 if prop == cv2.CAP_PROP_FRAME_WIDTH else 1
        return float(min(self.want[prop], self.size[axis]))

    def release(self):
        if self.size:
            FakeCamera.open_now -= 1
            self.size = None


@pytest.mark.parametrize(
    "max_size, expected, warns",
    [
        ({cv2.CAP_ANY: (1920, 1080)}, (1280, 720), False),
        ({cv2.CAP_ANY: (640, 480), cv2.CAP_DSHOW: (1280, 720)}, (1280, 720), False),
        ({cv2.CAP_ANY: (640, 480)}, (640, 480), True),
    ],
)
def test_camera_uses_best_available_size(monkeypatch, capsys, max_size, expected, warns):
    monkeypatch.setattr(cv2, "VideoCapture", FakeCamera)
    monkeypatch.setattr("sys.platform", "win32")
    monkeypatch.setattr(FakeCamera, "max_size", max_size)
    monkeypatch.setattr(FakeCamera, "open_now", 0)
    info = VideoSource(0).get_info()
    assert (info["width"], info["height"]) == expected
    assert ("Warning" in capsys.readouterr().out) is warns


def test_missing_camera_raises(monkeypatch):
    monkeypatch.setattr(cv2, "VideoCapture", FakeCamera)
    monkeypatch.setattr(FakeCamera, "max_size", {})
    with pytest.raises(ValueError):
        VideoSource(0)
