"""Schema describing the tracked ball."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field

from src.schemas.detection import BoundingBox


class Ball(BaseModel):
    """The tracked ball at a single point in time.

    Attributes:
        bounding_box: Current pixel-space bounding box of the ball.
        pitch_position: Ball position mapped onto pitch coordinates (meters),
            once homography is applied.
        possessor_track_id: Track ID of the player currently deemed to be in
            possession, if any.
        confidence: Detection confidence for this ball observation.
    """

    bounding_box: BoundingBox
    pitch_position: Optional[tuple[float, float]] = None
    possessor_track_id: Optional[int] = Field(default=None, ge=0)
    confidence: float = Field(ge=0.0, le=1.0)


__all__ = ["Ball"]
