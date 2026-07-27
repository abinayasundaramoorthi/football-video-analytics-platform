"""Schemas describing computed match analytics."""

from __future__ import annotations

from typing import Dict, List

from pydantic import BaseModel, Field

from src.utils.constants import TeamSide


class PossessionStats(BaseModel):
    """Ball-possession statistics for a match.

    Attributes:
        home_possession_pct: Percentage of tracked time the home team held
            possession, in ``[0.0, 100.0]``.
        away_possession_pct: Percentage of tracked time the away team held
            possession, in ``[0.0, 100.0]``.
    """

    home_possession_pct: float = Field(ge=0.0, le=100.0)
    away_possession_pct: float = Field(ge=0.0, le=100.0)


class PlayerSpeedStats(BaseModel):
    """Per-player speed and distance statistics.

    Attributes:
        track_id: Track ID of the player these stats describe.
        max_speed_mps: Maximum instantaneous speed observed, meters/second.
        average_speed_mps: Average speed over the analyzed window.
        distance_covered_m: Total distance covered, in meters.
    """

    track_id: int = Field(ge=0)
    max_speed_mps: float = Field(ge=0.0)
    average_speed_mps: float = Field(ge=0.0)
    distance_covered_m: float = Field(ge=0.0)


class MatchAnalytics(BaseModel):
    """Aggregate analytics computed for an analyzed match.

    Attributes:
        possession: Ball possession breakdown.
        player_speed_stats: Per-player speed/distance statistics, keyed by
            track ID.
        team_heatmap_grid: Occupancy heatmap grid per team side, as a 2D
            list of visit counts.
    """

    possession: PossessionStats
    player_speed_stats: Dict[int, PlayerSpeedStats] = Field(default_factory=dict)
    team_heatmap_grid: Dict[TeamSide, List[List[int]]] = Field(default_factory=dict)


__all__ = ["PossessionStats", "PlayerSpeedStats", "MatchAnalytics"]
