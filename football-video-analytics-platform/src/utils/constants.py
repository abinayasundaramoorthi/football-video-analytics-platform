"""Project-wide constants.

Values here are *true constants* (they never vary by environment and are
not user-configurable) - anything that could reasonably differ between
environments belongs in ``configs/*.yaml`` and :mod:`src.config.settings`
instead.
"""

from __future__ import annotations

from enum import Enum


class Environment(str, Enum):
    """Supported runtime environments."""

    DEVELOPMENT = "development"
    TESTING = "testing"
    PRODUCTION = "production"


class DetectionClass(str, Enum):
    """Canonical object classes produced by the detection module."""

    PLAYER = "player"
    GOALKEEPER = "goalkeeper"
    REFEREE = "referee"
    BALL = "ball"
    UNKNOWN = "unknown"


class TrackingAlgorithm(str, Enum):
    """Supported multi-object tracking algorithms."""

    BYTETRACK = "bytetrack"


class TeamSide(str, Enum):
    """Side of a team within a match."""

    HOME = "home"
    AWAY = "away"
    UNKNOWN = "unknown"


class FormationClusteringMethod(str, Enum):
    """Supported clustering strategies for formation detection."""

    KMEANS = "kmeans"
    DBSCAN = "dbscan"


#: ISO-ish timestamp format used for filenames (report exports, video clips).
FILENAME_TIMESTAMP_FORMAT = "%Y%m%d_%H%M%S"

#: Standard FIFA-regulation pitch dimensions (meters), used as sane fallback
#: defaults when homography configuration is not yet calibrated for a venue.
DEFAULT_PITCH_LENGTH_M = 105.0
DEFAULT_PITCH_WIDTH_M = 68.0

#: Number of players (outfield + goalkeeper) per side in standard football.
PLAYERS_PER_TEAM = 11

__all__ = [
    "Environment",
    "DetectionClass",
    "TrackingAlgorithm",
    "TeamSide",
    "FormationClusteringMethod",
    "FILENAME_TIMESTAMP_FORMAT",
    "DEFAULT_PITCH_LENGTH_M",
    "DEFAULT_PITCH_WIDTH_M",
    "PLAYERS_PER_TEAM",
]
