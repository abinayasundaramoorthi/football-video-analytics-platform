"""Schema describing a tracked player."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field

from src.schemas.detection import BoundingBox
from src.utils.constants import TeamSide


class Player(BaseModel):
    """A player tracked across one or more frames.

    Attributes:
        track_id: Stable identifier assigned by the tracker (consistent
            across frames for the same physical player).
        jersey_number: Detected/assigned jersey number, if known.
        team: Which side the player belongs to.
        bounding_box: Current pixel-space bounding box.
        pitch_position: Player position mapped onto pitch coordinates
            (meters, origin at a corner flag), once homography is applied.
        speed_mps: Instantaneous speed in meters per second, if computed.
    """

    track_id: int = Field(ge=0)
    jersey_number: Optional[int] = Field(default=None, ge=0, le=99)
    team: TeamSide = TeamSide.UNKNOWN
    bounding_box: BoundingBox
    pitch_position: Optional[tuple[float, float]] = None
    speed_mps: Optional[float] = Field(default=None, ge=0.0)


__all__ = ["Player"]
