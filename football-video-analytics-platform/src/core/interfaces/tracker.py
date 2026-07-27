"""Abstract interface (port) for multi-object tracking engines.

A concrete ByteTrack-backed implementation will be provided under
``src/tracking`` in a later phase.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List

from src.schemas.detection import Detection
from src.schemas.player import Player


class Tracker(ABC):
    """Contract for any multi-object tracking engine used by the platform.

    A tracker consumes per-frame detections and assigns/maintains stable
    identities (track IDs) across frames.
    """

    @abstractmethod
    def reset(self) -> None:
        """Reset all internal tracking state (e.g. before processing a new video)."""
        raise NotImplementedError

    @abstractmethod
    def update(self, detections: List[Detection], frame_index: int) -> List[Player]:
        """Update tracking state with a new frame's detections.

        Args:
            detections: Detections produced by a :class:`~src.core.interfaces.detector.Detector`
                for the current frame.
            frame_index: Zero-based index of the current frame.

        Returns:
            A list of :class:`~src.schemas.player.Player` objects with
            stable ``track_id`` values assigned.

        Raises:
            TrackingError: If the update step fails.
        """
        raise NotImplementedError


__all__ = ["Tracker"]
