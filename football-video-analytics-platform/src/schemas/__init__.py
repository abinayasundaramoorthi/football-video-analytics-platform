"""Pydantic data models shared across the API, dashboard, and domain layers.

Import schemas from this package::

    from src.schemas import Player, Ball, Frame, Match

Keeping a flat, curated ``__all__`` here means internal file re-organization
of the schemas package never breaks call sites.
"""

from src.schemas.analytics import MatchAnalytics, PlayerSpeedStats, PossessionStats
from src.schemas.ball import Ball
from src.schemas.configuration import ConfigurationSnapshot
from src.schemas.detection import BoundingBox, Detection
from src.schemas.detection_result import (
    DetectionSummary,
    FrameDetectionResult,
    VideoDetectionResult,
)
from src.schemas.formation import Formation, FormationLine
from src.schemas.frame import Frame
from src.schemas.job import DetectionJob, JobStatus
from src.schemas.match import Match, Team
from src.schemas.player import Player
from src.schemas.tracking import Track, TrackingResult, TrackPoint
from src.schemas.video_metadata import VideoMetadata

__all__ = [
    "MatchAnalytics",
    "PlayerSpeedStats",
    "PossessionStats",
    "Ball",
    "ConfigurationSnapshot",
    "BoundingBox",
    "Detection",
    "FrameDetectionResult",
    "VideoDetectionResult",
    "DetectionSummary",
    "Formation",
    "FormationLine",
    "Frame",
    "DetectionJob",
    "JobStatus",
    "Match",
    "Team",
    "Player",
    "Track",
    "TrackingResult",
    "TrackPoint",
    "VideoMetadata",
]
