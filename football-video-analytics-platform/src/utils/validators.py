"""Reusable validation helper functions.

These are plain functions (not Pydantic validators) so they can be shared
between Pydantic schemas, service-layer code, and API request handlers
without coupling everything to a specific schema class.
"""

from __future__ import annotations

from pathlib import Path

from src.exceptions import ValidationError
from src.utils.constants import DetectionClass


def validate_confidence(value: float, *, field_name: str = "confidence") -> float:
    """Validate that a confidence score lies within ``[0.0, 1.0]``.

    Args:
        value: The confidence score to validate.
        field_name: Name used in the raised error for clarity.

    Returns:
        The validated value, unchanged.

    Raises:
        ValidationError: If ``value`` is outside ``[0.0, 1.0]``.
    """
    if not 0.0 <= value <= 1.0:
        raise ValidationError(
            f"{field_name} must be between 0.0 and 1.0, got {value}.",
            details={"field": field_name, "value": value},
        )
    return value


def validate_bounding_box(x1: float, y1: float, x2: float, y2: float) -> None:
    """Validate that a bounding box has positive width and height.

    Args:
        x1: Left coordinate.
        y1: Top coordinate.
        x2: Right coordinate.
        y2: Bottom coordinate.

    Raises:
        ValidationError: If the box is degenerate or inverted.
    """
    if x2 <= x1 or y2 <= y1:
        raise ValidationError(
            "Bounding box must satisfy x2 > x1 and y2 > y1.",
            details={"x1": x1, "y1": y1, "x2": x2, "y2": y2},
        )


def validate_detection_class(class_name: str) -> str:
    """Validate that ``class_name`` is a known detection class.

    Args:
        class_name: Candidate detection class name.

    Returns:
        The validated class name.

    Raises:
        ValidationError: If ``class_name`` is not a recognized class.
    """
    valid_values = {member.value for member in DetectionClass}
    if class_name not in valid_values:
        raise ValidationError(
            f"Unknown detection class '{class_name}'. Expected one of {sorted(valid_values)}.",
            details={"class_name": class_name, "valid_values": sorted(valid_values)},
        )
    return class_name


def validate_file_exists(path: Path, *, field_name: str = "path") -> Path:
    """Validate that a file exists on disk.

    Args:
        path: Path to check.
        field_name: Name used in the raised error for clarity.

    Returns:
        The validated path.

    Raises:
        ValidationError: If the file does not exist.
    """
    if not path.is_file():
        raise ValidationError(
            f"{field_name} does not exist: {path}",
            details={"field": field_name, "path": str(path)},
        )
    return path


def validate_video_extension(path: Path, supported_formats: list[str]) -> Path:
    """Validate that ``path`` has one of the supported video extensions.

    Args:
        path: Candidate video file path.
        supported_formats: Allowed extensions (e.g. ``[".mp4", ".avi"]``).

    Returns:
        The validated path.

    Raises:
        ValidationError: If the extension is not supported.
    """
    if path.suffix.lower() not in {ext.lower() for ext in supported_formats}:
        raise ValidationError(
            f"Unsupported video format '{path.suffix}'. Expected one of {supported_formats}.",
            details={
                "path": str(path),
                "suffix": path.suffix,
                "supported_formats": supported_formats,
            },
        )
    return path


__all__ = [
    "validate_confidence",
    "validate_bounding_box",
    "validate_detection_class",
    "validate_file_exists",
    "validate_video_extension",
]
