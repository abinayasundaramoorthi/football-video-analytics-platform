"""Schema describing a single processed video frame."""

from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field

from src.schemas.ball import Ball
from src.schemas.detection import Detection
from src.schemas.player import Player


class Frame(BaseModel):
    """A single video frame and everything detected/tracked within it.

    Attributes:
        frame_index: Zero-based index of the frame within the source video.
        timestamp_seconds: Playback timestamp of the frame, in seconds.
        raw_detections: Unfiltered detector output for this frame.
        players: Players tracked in this frame (post tracking + team
            assignment).
        ball: The tracked ball in this frame, if detected.
    """

    frame_index: int = Field(ge=0)
    timestamp_seconds: float = Field(ge=0.0)
    raw_detections: List[Detection] = Field(default_factory=list)
    players: List[Player] = Field(default_factory=list)
    ball: Optional[Ball] = None


__all__ = ["Frame"]
