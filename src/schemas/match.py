"""Schemas describing a match and the two competing teams."""

from __future__ import annotations

from datetime import datetime
from typing import List, Optional
from uuid import UUID, uuid4

from pydantic import BaseModel, Field

from src.schemas.video_metadata import VideoMetadata
from src.utils.constants import TeamSide


class Team(BaseModel):
    """A team competing in a match.

    Attributes:
        name: Team display name.
        side: Which side of the match this team occupies.
        jersey_color: Primary jersey color, used for team-assignment
            clustering in later phases (hex string, e.g. ``"#FF0000"``).
    """

    name: str
    side: TeamSide
    jersey_color: Optional[str] = None


class Match(BaseModel):
    """A single football match being analyzed.

    Attributes:
        match_id: Unique identifier for this match analysis run.
        home_team: The home team.
        away_team: The away team.
        video_metadata: Metadata of the source video for this match.
        created_at: When this match analysis record was created (UTC).
    """

    match_id: UUID = Field(default_factory=uuid4)
    home_team: Team
    away_team: Team
    video_metadata: VideoMetadata
    created_at: datetime = Field(default_factory=datetime.utcnow)

    def teams(self) -> List[Team]:
        """Return both teams as a list, home first."""
        return [self.home_team, self.away_team]


__all__ = ["Team", "Match"]
