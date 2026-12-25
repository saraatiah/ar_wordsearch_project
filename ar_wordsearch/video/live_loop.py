"""Live loop: FPS counter, per-stage timings, pause, snapshot, quit."""

from __future__ import annotations

import os
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Deque, Dict, Optional

import cv2
import numpy as np

from ar_wordsearch.preprocessing import preprocess_image, to_grayscale
from ar_wordsearch.validation.live_testing import QualityGate, save_t1_snapshots
from ar_wordsearch.video.video_source import VideoSource

OnFrame = Callable[["FrameState"], None]

# Debug window name -> key in the preprocessing result.
DEBUG_WINDOWS = {
    "Enhanced Grayscale": "gray_enhanced",
    "Binary Image": "binary",
    "Small Grayscale": "small_gray",
    "Small Binary": "small_binary",
}


@dataclass
class FrameState:
    original: np.ndarray
    preprocess: Dict[str, object]
    is_good: bool
    sharpness: float
    read_ms: float
    preprocess_ms: float
    quality_ms: float
    median_fps: float
    paused: bool = False
    debug: bool = False
    extra: Dict[str, object] = field(default_factory=dict)


class LiveLoop:
    """T1 live pipeline. Optional ``on_frame`` lets later tasks attach T2/T3 work."""

    def __init__(
        self,
        source: VideoSource,
        snapshot_dir: str = "snapshots",
        denoise_method: str = "gaussian",
        threshold_method: str = "otsu",
        on_frame: Optional[OnFrame] = None,
        window_name: str = "Original Frame",
        words_path: str = "words.txt",
        debug: bool = False,
    ):
        self.source = source
        self.snapshot_dir = snapshot_dir
        self.words_path = words_path
        self.denoise_method = denoise_method
        self.threshold_method = threshold_method
        self.on_frame = on_frame
        self.window_name = window_name
        self.quality_gate = QualityGate(n=15, ratio=0.6)
        self.fps_history: Deque[float] = deque(maxlen=30)
        self.paused = False
        self.debug = debug
        self.last_state: Optional[FrameState] = None

    def process_frame(self, original_frame: np.ndarray) -> FrameState:
        start = time.perf_counter()
        results = preprocess_image(
            original_frame,
            denoise_method=self.denoise_method,
            threshold_method=self.threshold_method,
            use_normalization=True,
            use_clahe=True,
            use_sharpening=True,
        )
        preprocess_ms = (time.perf_counter() - start) * 1000

        start = time.perf_counter()
        original_gray = to_grayscale(original_frame)
        is_good, sharpness = self.quality_gate.update(original_gray)
        quality_ms = (time.perf_counter() - start) * 1000

        median_fps = float(np.median(self.fps_history)) if self.fps_history else 0.0
        state = FrameState(
            original=original_frame,
            preprocess=results,
            is_good=is_good,
            sharpness=sharpness,
            read_ms=0.0,
            preprocess_ms=preprocess_ms,
            quality_ms=quality_ms,
            median_fps=median_fps,
            paused=self.paused,
            debug=self.debug,
        )
        if self.on_frame is not None:
            self.on_frame(state)
        self.last_state = state
        return state

    def draw_status(self, state: FrameState) -> np.ndarray:
        display = state.extra.get("display")
        if display is None:
            display = state.original.copy()
        else:
            display = display.copy()
        # The application's own bar goes on the video; the details below are for
        # debug mode, where they may cover part of it.
        draw_bar = state.extra.get("draw_bar")
        if callable(draw_bar):
            draw_bar(display, state)
            if not state.debug:
                return display
        height, width = display.shape[:2]
        status = "GOOD FRAME" if state.is_good else "BLURRY FRAME"
        status_color = (0, 255, 0) if state.is_good else (0, 0, 255)
        lines = [
            (f"Resolution: {width}x{height}", (255, 255, 255)),
            (f"Median FPS: {state.median_fps:.1f}", (0, 255, 0)),
            (f"Read: {state.read_ms:.2f} ms", (0, 255, 255)),
            (f"Preprocessing: {state.preprocess_ms:.2f} ms", (0, 255, 255)),
            (f"Quality Check: {state.quality_ms:.2f} ms", (0, 255, 255)),
            (f"Sharpness: {state.sharpness:.1f}", (255, 255, 0)),
            (f"Frame Status: {status}", status_color),
            ("P: Pause | S: Snapshot | R: Read again | C: Reset | X: Save T3 | D: Debug | Q: Exit", (255, 255, 255)),
        ]
        extra_ms = state.extra.get("status_lines")
        if extra_ms:
            lines.extend(extra_ms)
        y = 80 if callable(draw_bar) else 35
        for text, color in lines:
            cv2.putText(display, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
            y += 35
        return display

    def save_snapshot(self, state: FrameState) -> None:
        os.makedirs(self.snapshot_dir, exist_ok=True)
        timestamp = int(time.time() * 1000)
        save_t1_snapshots(
            self.snapshot_dir,
            timestamp,
            state.original,
            state.preprocess["gray_enhanced"],
            state.preprocess["binary"],
        )
        extra_saver = state.extra.get("save_snapshot")
        if callable(extra_saver):
            extra_saver(self.snapshot_dir, timestamp, state)
        print("Original, enhanced, and binary images saved.")

    def run(
        self,
        max_frames: Optional[int] = None,
        display: bool = True,
        wait_ms: int = 1,
    ) -> None:
        os.makedirs(self.snapshot_dir, exist_ok=True)
        frame_index = 0
        try:
            while True:
                loop_start = time.perf_counter()
                if not self.paused:
                    start = time.perf_counter()
                    original_frame = self.source.read()
                    read_ms = (time.perf_counter() - start) * 1000
                    if original_frame is None:
                        break
                    state = self.process_frame(original_frame)
                    state.read_ms = read_ms
                elif self.last_state is None:
                    break
                else:
                    state = self.last_state
                    state.paused = True

                if display:
                    shown = self.draw_status(state)
                    cv2.imshow(self.window_name, shown)
                    if self.debug:
                        for name, key in DEBUG_WINDOWS.items():
                            cv2.imshow(name, state.preprocess[key])
                    for name, image in (state.extra.get("windows") or {}).items():
                        if image is None:
                            _close_window(name)
                        else:
                            cv2.imshow(name, image)

                key = cv2.waitKey(wait_ms) & 0xFF if display else 255
                if 65 <= key <= 90:
                    key += 32

                loop_time = time.perf_counter() - loop_start
                if not self.paused and loop_time > 0:
                    self.fps_history.append(1.0 / loop_time)
                    if self.last_state is not None:
                        self.last_state.median_fps = float(np.median(self.fps_history))

                extra_key = state.extra.get("on_key")
                if callable(extra_key) and key != 255:
                    extra_key(key, state)

                if key == ord("q"):
                    break
                if key == ord("p"):
                    self.paused = not self.paused
                elif key == ord("d"):
                    self.debug = not self.debug
                    if not self.debug:
                        for name in DEBUG_WINDOWS:
                            _close_window(name)
                elif key == ord("s"):
                    self.save_snapshot(state)

                frame_index += 1
                if max_frames is not None and frame_index >= max_frames:
                    break
        finally:
            self.source.release()
            if display:
                cv2.destroyAllWindows()


def _close_window(name: str) -> None:
    try:
        cv2.destroyWindow(name)
    except cv2.error:
        pass  # It was never opened.
