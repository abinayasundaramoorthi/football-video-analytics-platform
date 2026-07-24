"""Centralized exception system for the Football Tactical Intelligence Platform.

Import exceptions from this package rather than from submodules directly::

    from src.exceptions import ConfigurationError, ModelLoadError

This keeps call sites decoupled from the internal file layout of the
exceptions package.
"""

from src.exceptions.base import FootballTacticalIntelligenceError
from src.exceptions.custom_exceptions import (
    APIError,
    ConfigurationError,
    DetectionError,
    HomographyError,
    ModelLoadError,
    TrackingError,
    ValidationError,
    VideoProcessingError,
)

__all__ = [
    "FootballTacticalIntelligenceError",
    "ConfigurationError",
    "ValidationError",
    "ModelLoadError",
    "DetectionError",
    "TrackingError",
    "HomographyError",
    "VideoProcessingError",
    "APIError",
]
