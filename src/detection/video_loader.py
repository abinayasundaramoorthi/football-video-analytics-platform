"""Video frame loading for the detection pipeline.

Wraps :func:`src.utils.video.open_video_capture` with a generator-based
frame reader that supports frame skipping (for faster, approximate
processing) and yields fixed-size batches for efficient batched inference.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator, List

import numpy as np

from src.exceptions import VideoProcessingError
from src.schemas.video_metadata import VideoMetadata
from src.utils.logger import get_logger
from src.utils.video import extract_video_metadata, open_video_capture

logger = get_logger(__name__)


class VideoFrameLoader:
    """Streams frames from a video file, one at a time or in batches.

    Args:
        video_path: Path to the source video file.
        supported_formats: Extensions considered valid (from configuration).
        frame_skip: Number of frames to skip between each yielded frame
            (``0`` processes every frame, ``1`` processes every other
            frame, etc.).
    """

    def __init__(
        self,
        video_path: Path,
        supported_formats: List[str],
        frame_skip: int = 0,
    ) -> None:
        self.video_path = video_path
        self.frame_skip = max(0, frame_skip)
        self.metadata: VideoMetadata = extract_video_metadata(video_path, supported_formats)

    def frames(self) -> Iterator[tuple[int, np.ndarray]]:
        """Yield ``(frame_index, frame_image)`` pairs from the video, respecting frame_skip.

        Yields:
            Tuples of the original (unskipped) frame index and the BGR
            frame image.

        Raises:
            VideoProcessingError: If a frame cannot be read/decoded despite
                the capture reporting it as available.
        """
        capture = open_video_capture(self.video_path)
        frame_index = 0

        try:
            while True:
                success, frame = capture.read()
                if not success:
                    break

                if self.frame_skip == 0 or frame_index % (self.frame_skip + 1) == 0:
                    yield frame_index, frame

                frame_index += 1
        finally:
            capture.release()
            logger.debug(
                "Finished streaming frames | path={path} total_read={count}",
                path=str(self.video_path),
                count=frame_index,
            )

    def batches(self, batch_size: int) -> Iterator[List[tuple[int, np.ndarray]]]:
        """Yield lists of ``(frame_index, frame_image)`` pairs of size ``batch_size``.

        Args:
            batch_size: Maximum number of frames per batch (the final batch
                may be smaller).

        Yields:
            Batches of ``(frame_index, frame_image)`` tuples.

        Raises:
            VideoProcessingError: If ``batch_size`` is not positive.
        """
        if batch_size <= 0:
            raise VideoProcessingError(
                f"batch_size must be positive, got {batch_size}.",
                details={"batch_size": batch_size},
            )

        buffer: List[tuple[int, np.ndarray]] = []
        for frame_index, frame in self.frames():
            buffer.append((frame_index, frame))
            if len(buffer) >= batch_size:
                yield buffer
                buffer = []

        if buffer:
            yield buffer


__all__ = ["VideoFrameLoader"]
