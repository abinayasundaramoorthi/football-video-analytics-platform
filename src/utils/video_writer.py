"""Video writer utility for exporting annotated frame sequences to disk."""

from __future__ import annotations

from pathlib import Path
from types import TracebackType
from typing import Optional, Type

import cv2
import numpy as np

from src.exceptions import VideoProcessingError
from src.utils.logger import get_logger

logger = get_logger(__name__)


class VideoWriter:
    """Thin, config-driven wrapper around :class:`cv2.VideoWriter`.

    Supports use as a context manager to guarantee the underlying writer is
    released even if an exception occurs mid-write::

        with VideoWriter(output_path, fps=25, frame_size=(1920, 1080), codec="mp4v") as writer:
            for frame in frames:
                writer.write(frame)
    """

    def __init__(
        self,
        output_path: Path,
        fps: float,
        frame_size: tuple[int, int],
        codec: str = "mp4v",
    ) -> None:
        """Initialize the video writer.

        Args:
            output_path: Destination path for the encoded video file.
            fps: Output frame rate.
            frame_size: ``(width, height)`` of each frame, in pixels.
            codec: Four-character codec code (e.g. ``"mp4v"``, ``"avc1"``).

        Raises:
            VideoProcessingError: If the writer cannot be opened (e.g.
                unsupported codec, unwritable path).
        """
        self.output_path = output_path
        self.fps = fps
        self.frame_size = frame_size
        self.codec = codec
        self._frames_written = 0

        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*codec)
        self._writer = cv2.VideoWriter(str(output_path), fourcc, fps, frame_size)

        if not self._writer.isOpened():
            raise VideoProcessingError(
                f"Failed to open video writer for: {output_path}",
                details={"path": str(output_path), "codec": codec, "fps": fps},
            )

        logger.debug(
            "Opened video writer | path={path} fps={fps} size={size} codec={codec}",
            path=str(output_path),
            fps=fps,
            size=frame_size,
            codec=codec,
        )

    def write(self, frame: np.ndarray) -> None:
        """Write a single BGR frame to the output video.

        Args:
            frame: BGR image, shape ``(height, width, 3)`` matching
                ``frame_size`` passed to the constructor.

        Raises:
            VideoProcessingError: If the frame dimensions do not match the
                configured output size.
        """
        height, width = frame.shape[:2]
        expected_width, expected_height = self.frame_size
        if (width, height) != (expected_width, expected_height):
            raise VideoProcessingError(
                "Frame size does not match configured video writer size.",
                details={
                    "expected": self.frame_size,
                    "received": (width, height),
                    "path": str(self.output_path),
                },
            )

        self._writer.write(frame)
        self._frames_written += 1

    def release(self) -> None:
        """Release the underlying writer, finalizing the output file."""
        if self._writer.isOpened():
            self._writer.release()
            logger.debug(
                "Released video writer | path={path} frames_written={count}",
                path=str(self.output_path),
                count=self._frames_written,
            )

    def __enter__(self) -> VideoWriter:
        return self

    def __exit__(
        self,
        exc_type: Optional[Type[BaseException]],
        exc_value: Optional[BaseException],
        traceback: Optional[TracebackType],
    ) -> None:
        self.release()


__all__ = ["VideoWriter"]
