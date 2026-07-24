"""Abstract interface (port) for end-to-end video processing pipelines.

A concrete implementation will orchestrate a
:class:`~src.core.interfaces.detector.Detector`,
:class:`~src.core.interfaces.tracker.Tracker`, homography, and formation
detection into a single per-video pipeline. That orchestration logic will
be provided under ``src/services`` in a later phase.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import List

from src.schemas.frame import Frame


class VideoProcessor(ABC):
    """Contract for a component that processes a full video into frames."""

    @abstractmethod
    def process(self, video_path: Path) -> List[Frame]:
        """Process an entire video file into a sequence of analyzed frames.

        Args:
            video_path: Path to the source video file.

        Returns:
            A chronologically ordered list of processed
            :class:`~src.schemas.frame.Frame` objects.

        Raises:
            VideoProcessingError: If the video cannot be read or processed.
        """
        raise NotImplementedError


__all__ = ["VideoProcessor"]
