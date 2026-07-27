"""Schemas describing multi-object tracking output over time."""

from __future__ import annotations

from typing import Dict, List

from pydantic import BaseModel, Field

from src.schemas.detection import BoundingBox


class TrackPoint(BaseModel):
    """A single tracked object's state at one frame.

    Attributes:
        frame_index: Frame this observation belongs to.
        bounding_box: Pixel-space bounding box at this frame.
    """

    frame_index: int = Field(ge=0)
    bounding_box: BoundingBox


class Track(BaseModel):
    """The full trajectory of one tracked object across a video.

    Attributes:
        track_id: Stable identifier assigned by the tracking algorithm.
        class_name: Object class this track represents (e.g. ``"player"``).
        points: Ordered list of per-frame observations for this track.
    """

    track_id: int = Field(ge=0)
    class_name: str
    points: List[TrackPoint] = Field(default_factory=list)

    @property
    def first_frame(self) -> int | None:
        """Index of the first frame this track appears in, if any."""
        return self.points[0].frame_index if self.points else None

    @property
    def last_frame(self) -> int | None:
        """Index of the last frame this track appears in, if any."""
        return self.points[-1].frame_index if self.points else None


class TrackingResult(BaseModel):
    """The aggregate result of running tracking over an entire video.

    Attributes:
        video_path: Path to the source video that was processed.
        algorithm: Name of the tracking algorithm used (e.g. ``"bytetrack"``).
        tracks: Mapping of ``track_id`` to its full :class:`Track`.
        total_frames: Total number of frames processed.
    """

    video_path: str
    algorithm: str
    tracks: Dict[int, Track] = Field(default_factory=dict)
    total_frames: int = Field(ge=0)


__all__ = ["TrackPoint", "Track", "TrackingResult"]
