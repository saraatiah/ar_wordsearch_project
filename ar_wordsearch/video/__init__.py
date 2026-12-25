"""Video capture and dual-resolution scaling."""

from ar_wordsearch.video.dual_resolution import (
    DEFAULT_DETECT_SCALE,
    downscale_for_detection,
    make_detection_pair,
)
from ar_wordsearch.video.video_source import VideoSource

__all__ = [
    "DEFAULT_DETECT_SCALE",
    "VideoSource",
    "downscale_for_detection",
    "make_detection_pair",
]
