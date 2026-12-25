"""Command-line entry: ``python -m ar_wordsearch --source 0 --words words.txt``."""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Optional, Union

import cv2
import numpy as np

from ar_wordsearch.grid.detection import GridDetector
from ar_wordsearch.recognition.letter_reader import LetterReader
from ar_wordsearch.search.word_search import load_words
from ar_wordsearch.tracking import Tracker, TrackerFrameResult, TrackingState
from ar_wordsearch.tracking.occlusion import OcclusionDetector
from ar_wordsearch.tracking.pose_smoother import PoseSmoother
from ar_wordsearch.video.live_loop import FrameState, LiveLoop
from ar_wordsearch.video.video_source import VideoSource
from ar_wordsearch.visualization.ar_overlay import OverlayLayer, word_strokes
from ar_wordsearch.visualization.overlay import draw_grid_overlay, draw_results, report_text
from ar_wordsearch.visualization.status_bar import draw_status_bar

STATE_COLORS = {
    TrackingState.SEARCH: (0, 0, 255),
    TrackingState.LOCK: (0, 165, 255),
    TrackingState.READ: (0, 255, 255),
    TrackingState.TRACK: (0, 255, 0),
    TrackingState.LOST: (0, 0, 255),
}


def parse_source(raw: str) -> Union[int, str]:
    try:
        return int(raw)
    except ValueError:
        return raw


class AppSession:
    """T1-T5 live: the tracker decides per frame whether to detect, read, or track,
    and the found words are drawn on the paper in the camera frame."""

    def __init__(self, words_path: str = "words.txt", cell_size: int = 64):
        self.detector = GridDetector(cell_size=cell_size)
        self._reader = None
        self._tracker = None
        self.words = load_words(words_path) if os.path.exists(words_path) else []
        self.result: Optional[TrackerFrameResult] = None
        self.show_t3 = False
        self.t3_view = None
        self.t3_data = None
        self._drawn_recognition = None
        self._last_report = None
        self._warned_blurred = False
        self.overlay = OverlayLayer()
        self.smoother = PoseSmoother()
        self.occlusion = OcclusionDetector()
        self.hidden = None  # Covered cells of the last drawn frame.
        self.pose = None  # Smoothed warp -> image homography of that frame.
        self._last_grid = None
        self.ar_ms = 0.0

    @property
    def reader(self) -> LetterReader:
        if self._reader is None:
            self._reader = LetterReader()
        return self._reader

    @property
    def tracker(self) -> Tracker:
        if self._tracker is None:
            self._tracker = Tracker(self.detector, self.reader, self.words)
        return self._tracker

    def on_frame(self, state: FrameState) -> None:
        prepared = state.preprocess
        start = time.perf_counter()
        result = self.tracker.update(
            prepared["gray_enhanced"], prepared["small_gray"], state.is_good
        )
        ms = (time.perf_counter() - start) * 1000
        self.result = result
        # In LOST the last pose is kept for recovery, but it is not where the
        # paper is now, so it must not be drawn.
        lost = result.state in (TrackingState.SEARCH, TrackingState.LOST)
        grid = None if lost else result.grid
        state.extra["grid"] = grid
        state.extra["tracking"] = result
        start = time.perf_counter()
        display = self._draw_ar(state, result, grid)
        self.ar_ms = (time.perf_counter() - start) * 1000
        state.extra["display"] = display
        state.extra["draw_bar"] = self._draw_bar
        state.extra["status_lines"] = _status_lines(result, ms, self.ar_ms)
        self._report(result)
        if self.show_t3:
            self._draw_t3(result)
        show_warped = state.debug and grid is not None
        windows = {"Warped Grid (T2)": grid.warped if show_warped else None}
        if self.t3_view is not None:
            windows["T3 - Letters and Words"] = self.t3_view
        state.extra["windows"] = windows
        state.extra["on_key"] = self.on_key
        state.extra["save_snapshot"] = self._save_snapshot

    def _draw_ar(self, state: FrameState, result: TrackerFrameResult, grid):
        """The camera frame with the word lines on the paper."""
        if state.debug:
            display = draw_grid_overlay(state.original, grid, True, label_pos=(20, 700))
        else:
            display = state.original.copy()
        if result.state is not TrackingState.TRACK or grid is None:
            self.smoother.reset()
            self.hidden = self.pose = self._last_grid = None
            if grid is not None and not state.debug:
                # Found but not read yet: only show where the grid is.
                quad = np.round(grid.corners).astype(np.int32)
                cv2.polylines(display, [quad], True, STATE_COLORS[result.state], 2, cv2.LINE_AA)
            return display

        warped = grid.warped
        if grid is self._last_grid:
            # The pose was not updated, so its warp is from an older frame.
            warped = grid.warp_gray(state.preprocess["gray_enhanced"])
        self._last_grid = grid
        self.pose = self.smoother.update(grid)
        self.occlusion.reader = self.reader
        self.hidden = self.occlusion.update(grid, warped, result.recognition)
        strokes = word_strokes(result.recognition, result.words or [])
        self.overlay.update(grid, strokes, self.hidden)
        return self.overlay.project(display, self.pose)

    def _draw_bar(self, display, state: FrameState) -> None:
        result = state.extra["tracking"]
        note = "PAUSED" if state.paused else "" if state.is_good else "BLURRY"
        draw_status_bar(
            display, result.state.value, STATE_COLORS[result.state], state.median_fps,
            result.words, note,
        )

    def reset(self) -> None:
        """Forget the paper and all statistics, as if the program had just started."""
        self.tracker.reset()
        self.smoother.reset()
        self.occlusion.reset()
        self.overlay = OverlayLayer()
        self.result = self.hidden = self.pose = self._last_grid = None
        self.show_t3 = False
        self.t3_view = self.t3_data = None
        self._drawn_recognition = self._last_report = None
        self._warned_blurred = False
        print("Reset: looking for a paper")

    def on_key(self, key: int, state: FrameState) -> None:
        if key == ord("r"):
            self._read_again()
        elif key == ord("x"):
            self._save_t3()
        elif key == ord("c"):
            self.reset()

    def _read_again(self) -> None:
        """Open the T3 window and read the paper again from scratch."""
        self.show_t3 = True
        self._last_report = None
        self._warned_blurred = False
        if self.tracker.force_read():
            print("T3: reading the paper again")
        else:
            print("T3: no paper is being tracked yet - hold it still in front of the camera")

    def _report(self, result: TrackerFrameResult) -> None:
        """Print the letters and words when they are new or have changed."""
        if result.reason.startswith("unreliable_letters") and not self._warned_blurred:
            self._warned_blurred = True
            print("T3: the letters are too blurred to read - hold the paper still or closer")
        if result.recognition is None or result.words is None:
            return
        self._warned_blurred = False
        report = report_text(result.recognition, result.words)
        if report != self._last_report:
            self._last_report = report
            print("\n========== T3 RESULT ==========")
            print(report)

    def _draw_t3(self, result: TrackerFrameResult) -> None:
        rec = result.recognition
        if rec is None or rec is self._drawn_recognition or result.state is not TrackingState.TRACK:
            return
        self._drawn_recognition = rec
        self.t3_view = draw_results(result.grid, rec, result.words, show_top3=True)
        self.t3_data = {
            "recognition": rec.to_dict(),
            "words": [r.to_dict() for r in result.words],
        }

    def _save_t3(self) -> None:
        if self.t3_view is None:
            print("T3: press R first to read the grid")
            return
        os.makedirs("snapshots", exist_ok=True)
        ts = int(time.time() * 1000)
        png = os.path.join("snapshots", f"t3_screenshot_{ts}.png")
        cv2.imwrite(png, self.t3_view)
        with open(os.path.join("snapshots", f"t3_screenshot_{ts}.json"), "w", encoding="utf-8") as f:
            json.dump(self.t3_data, f, indent=1)
        print("T3 screenshot saved:", png)

    @staticmethod
    def _save_snapshot(directory, timestamp, state: FrameState) -> None:
        grid = state.extra.get("grid")
        cv2.imwrite(
            os.path.join(directory, f"overlay_{timestamp}.jpg"),
            draw_grid_overlay(state.original, grid, True),
        )
        cv2.imwrite(os.path.join(directory, f"ar_{timestamp}.png"), state.extra["display"])
        if grid is not None:
            cv2.imwrite(os.path.join(directory, f"warped_{timestamp}.png"), grid.warped)


def _status_lines(result: TrackerFrameResult, ms: float, ar_ms: float) -> list:
    stats = result.stats
    share = 100 * stats.n_full_detect_eligible / max(1, stats.n_eligible_stable)
    words = result.words or []
    found = sum(w.found for w in words)
    return [
        (f"State: {result.state.value}", STATE_COLORS[result.state]),
        (f"Tracker: {ms:.2f} ms", (0, 255, 255)),
        (f"AR Drawing: {ar_ms:.2f} ms", (0, 255, 255)),
        (f"Full Detection: {share:.0f}% of frames", (0, 255, 255)),
        (f"Words Found: {found}/{len(words)}" if words else "Words Found: -", (0, 255, 0)),
    ]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="AR Word Search (classical CV)")
    parser.add_argument("--source", default="0", help="Webcam index, video file, image file, or image folder")
    parser.add_argument("--words", default="words.txt", help="Word list, one word per line")
    parser.add_argument("--snapshots", default="snapshots")
    parser.add_argument("--denoise", default="gaussian", choices=["gaussian", "median", "bilateral", "none"])
    parser.add_argument("--threshold", default="otsu", choices=["otsu", "adaptive", "adaptive_mean"])
    parser.add_argument("--no-display", action="store_true")
    parser.add_argument("--debug", action="store_true", help="Show the intermediate images (D key toggles)")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument(
        "--mirror", action="store_true",
        help="For webcams that deliver a mirrored image: flip every frame back",
    )
    parser.add_argument("--cell-size", type=int, default=64)
    return parser


def run(
    source: Union[int, str] = 0,
    words_path: str = "words.txt",
    snapshot_dir: str = "snapshots",
    denoise_method: str = "gaussian",
    threshold_method: str = "otsu",
    display: bool = True,
    max_frames: Optional[int] = None,
    on_frame=None,
    cell_size: int = 64,
    debug: bool = False,
    mirror: bool = False,
) -> LiveLoop:
    video = VideoSource(source, mirror=mirror)
    session = AppSession(words_path=words_path, cell_size=cell_size)
    loop = LiveLoop(
        video,
        snapshot_dir=snapshot_dir,
        denoise_method=denoise_method,
        threshold_method=threshold_method,
        on_frame=on_frame or session.on_frame,
        words_path=words_path,
        debug=debug,
    )
    loop.session = session
    loop.run(max_frames=max_frames, display=display)
    return loop


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    os.makedirs(args.snapshots, exist_ok=True)
    run(
        source=parse_source(args.source),
        words_path=args.words,
        snapshot_dir=args.snapshots,
        denoise_method=args.denoise,
        threshold_method=args.threshold,
        display=not args.no_display,
        max_frames=args.max_frames,
        cell_size=args.cell_size,
        debug=args.debug,
        mirror=args.mirror,
    )


if __name__ == "__main__":
    main()
