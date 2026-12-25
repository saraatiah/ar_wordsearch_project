"""Unified frame input from a webcam, a video file, or a folder of images."""

from __future__ import annotations

import glob
import os
import sys
from typing import Any, Dict, Optional, Union

import cv2
import numpy as np

Frame = np.ndarray
_IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")


class VideoSource:
    """Read frames through one interface for camera, file, or image folder."""

    def __init__(
        self,
        source: Union[int, str] = 0,
        width: int = 1280,
        height: int = 720,
        mirror: bool = False,
    ):
        """``mirror`` turns every frame back when the camera delivers it mirrored."""
        self.source = source
        self.mirror = mirror
        self.capture: Optional[cv2.VideoCapture] = None
        self.image_files = []
        self.image_index = 0
        self.mode = "video"

        if isinstance(source, str) and os.path.isdir(source):
            self._open_image_folder(source)
            return

        if isinstance(source, str) and os.path.isfile(source):
            ext = os.path.splitext(source)[1].lower()
            if ext in _IMAGE_EXTENSIONS:
                self.mode = "images"
                self.image_files = [source]
                return

        if isinstance(source, int):
            self.capture = _open_camera(source, width, height)
        else:
            self.capture = cv2.VideoCapture(source)
        if not self.capture.isOpened():
            raise ValueError(f"Cannot open video source: {source}")
        self.mode = "video"

    def _open_image_folder(self, folder: str) -> None:
        extensions = ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif", "*.tiff", "*.webp"]
        files = []
        for ext in extensions:
            files.extend(glob.glob(os.path.join(folder, ext)))
        files.sort()
        if not files:
            raise ValueError(f"No images found in folder: {folder}")
        self.image_files = files
        self.mode = "images"

    def read(self) -> Optional[Frame]:
        frame = self._read_raw()
        return cv2.flip(frame, 1) if self.mirror and frame is not None else frame

    def _read_raw(self) -> Optional[Frame]:
        if self.mode == "images":
            while self.image_index < len(self.image_files):
                path = self.image_files[self.image_index]
                self.image_index += 1
                frame = cv2.imread(path)
                if frame is not None:
                    return frame
                print(f"Warning: skipping unreadable image: {path}")
            return None

        assert self.capture is not None
        ok, frame = self.capture.read()
        if not ok:
            return None
        return frame

    def get_info(self) -> Dict[str, Any]:
        if self.mode == "images":
            return {
                "mode": self.mode,
                "total_images": len(self.image_files),
                "current_image": self.image_index,
            }
        assert self.capture is not None
        return {
            "mode": self.mode,
            "fps": self.capture.get(cv2.CAP_PROP_FPS),
            "width": self.capture.get(cv2.CAP_PROP_FRAME_WIDTH),
            "height": self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT),
        }

    def release(self) -> None:
        if self.capture is not None:
            self.capture.release()
            self.capture = None


def _open_camera(index: int, width: int, height: int) -> cv2.VideoCapture:
    """Open a camera at ``width`` x ``height``, or as close as it can get.

    A driver may silently ignore the requested size, so the actual one is read
    back. MJPG is requested because many USB cameras only offer 720p with it.
    """
    backends = [cv2.CAP_ANY]
    if sys.platform == "win32":
        backends.append(cv2.CAP_DSHOW)

    best_backend, best_size = cv2.CAP_ANY, (0, 0)
    for backend in backends:
        capture, size = _try_camera(index, backend, width, height)
        if size[0] >= width and size[1] >= height:
            return capture
        # A camera can only be opened once, so release it before trying again.
        capture.release()
        if size[0] * size[1] > best_size[0] * best_size[1]:
            best_backend, best_size = backend, size

    capture, size = _try_camera(index, best_backend, width, height)
    if capture.isOpened():
        print(
            f"Warning: camera {index} gives {size[0]}x{size[1]}, not {width}x{height}. "
            "Small letters may not be readable; hold the paper closer."
        )
    return capture


def _try_camera(index: int, backend: int, width: int, height: int):
    capture = cv2.VideoCapture(index, backend)
    if not capture.isOpened():
        return capture, (0, 0)
    capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    size = (
        int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
        int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    )
    return capture, size
