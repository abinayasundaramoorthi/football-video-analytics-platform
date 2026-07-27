"""Video I/O utility helpers built on top of OpenCV.

This module only deals with reading metadata and frames from video files.
It intentionally contains no computer-vision algorithms (detection,
tracking, homography); those live in their own dedicated modules and will
be implemented in a later phase.
"""

from __future__ import annotations

from pathlib import Path

import cv2

from src.exceptions import VideoProcessingError
from src.schemas.video_metadata import VideoMetadata
from src.utils.logger import get_logger
from src.utils.validators import validate_file_exists, validate_video_extension

logger = get_logger(__name__)


def open_video_capture(path: Path) -> cv2.VideoCapture:
    """Open a video file and return an OpenCV ``VideoCapture`` handle.

    Args:
        path: Path to the video file.

    Returns:
        An opened ``cv2.VideoCapture`` instance. Callers are responsible for
        calling ``.release()`` when done (or using it as a context via
        :func:`video_capture_context`).

    Raises:
        VideoProcessingError: If the file cannot be opened by OpenCV.
    """
    validate_file_exists(path, field_name="video_path")

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        raise VideoProcessingError(
            f"Failed to open video file: {path}",
            details={"path": str(path)},
        )

    logger.debug("Opened video capture for {path}", path=str(path))
    return capture


def extract_video_metadata(path: Path, supported_formats: list[str]) -> VideoMetadata:
    """Extract basic metadata (fps, resolution, frame count, duration) from a video.

    Args:
        path: Path to the video file.
        supported_formats: Extensions considered valid (from configuration).

    Returns:
        A populated :class:`~src.schemas.video_metadata.VideoMetadata` instance.

    Raises:
        VideoProcessingError: If the video cannot be opened or metadata is
            unreadable/invalid.
    """
    validate_video_extension(path, supported_formats)
    capture = open_video_capture(path)

    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

        if fps <= 0 or frame_count <= 0 or width <= 0 or height <= 0:
            raise VideoProcessingError(
                f"Invalid or unreadable metadata for video: {path}",
                details={
                    "fps": fps,
                    "frame_count": frame_count,
                    "width": width,
                    "height": height,
                },
            )

        duration_seconds = frame_count / fps

        return VideoMetadata(
            file_path=path,
            fps=fps,
            frame_count=frame_count,
            width=width,
            height=height,
            duration_seconds=duration_seconds,
        )
    finally:
        capture.release()
        logger.debug("Released video capture for {path}", path=str(path))


__all__ = ["open_video_capture", "extract_video_metadata"]
