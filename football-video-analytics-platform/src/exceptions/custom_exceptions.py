"""Concrete exception types used throughout the platform.

Each exception maps to a distinct failure domain (configuration, model
loading, tracking, ...) so that calling code can catch precisely what it
knows how to handle and let everything else propagate.
"""

from __future__ import annotations

from src.exceptions.base import FootballTacticalIntelligenceError


class ConfigurationError(FootballTacticalIntelligenceError):
    """Raised when configuration loading, merging, or validation fails."""

    http_status_code = 500


class ValidationError(FootballTacticalIntelligenceError):
    """Raised when input data fails schema or business-rule validation."""

    http_status_code = 422


class ModelLoadError(FootballTacticalIntelligenceError):
    """Raised when a detection/tracking/formation model fails to load."""

    http_status_code = 500


class DetectionError(FootballTacticalIntelligenceError):
    """Raised when object detection inference fails."""

    http_status_code = 500


class TrackingError(FootballTacticalIntelligenceError):
    """Raised when multi-object tracking fails or produces an invalid state."""

    http_status_code = 500


class HomographyError(FootballTacticalIntelligenceError):
    """Raised when pitch calibration / homography computation fails."""

    http_status_code = 500


class VideoProcessingError(FootballTacticalIntelligenceError):
    """Raised when reading, decoding, or writing video data fails."""

    http_status_code = 422


class APIError(FootballTacticalIntelligenceError):
    """Raised for generic API-layer failures not covered by a specific type."""

    http_status_code = 500


__all__ = [
    "ConfigurationError",
    "ValidationError",
    "ModelLoadError",
    "DetectionError",
    "TrackingError",
    "HomographyError",
    "VideoProcessingError",
    "APIError",
]
