"""Schemas describing detected tactical formations."""

from __future__ import annotations

from typing import List

from pydantic import BaseModel, Field

from src.utils.constants import TeamSide


class FormationLine(BaseModel):
    """A single tactical line within a formation (e.g. the back four).

    Attributes:
        line_index: Zero-based index of the line, ordered from
            goalkeeper-nearest (defense) to furthest (attack).
        player_track_ids: Track IDs of players assigned to this line.
        average_y_position: Mean pitch-coordinate depth of the line, meters.
    """

    line_index: int = Field(ge=0)
    player_track_ids: List[int] = Field(default_factory=list)
    average_y_position: float


class Formation(BaseModel):
    """A team's detected tactical formation at a point in time.

    Attributes:
        team: Which team this formation describes.
        frame_index: Frame at which this formation snapshot was computed.
        formation_label: Human-readable label (e.g. ``"4-3-3"``), if resolved.
        lines: The tactical lines making up the formation, defense-to-attack.
    """

    team: TeamSide
    frame_index: int = Field(ge=0)
    formation_label: str | None = None
    lines: List[FormationLine] = Field(default_factory=list)


__all__ = ["FormationLine", "Formation"]
