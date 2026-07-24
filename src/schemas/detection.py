"""Schemas describing raw object-detection output.

These models represent the output of the (future) detection module before
any tracking identity has been assigned - i.e. a single bounding box on a
single frame with a class label and confidence score.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator


class BoundingBox(BaseModel):
    """An axis-aligned bounding box in pixel coordinates.

    Attributes:
        x1: Left edge, in pixels.
        y1: Top edge, in pixels.
        x2: Right edge, in pixels.
        y2: Bottom edge, in pixels.
    """

    model_config = ConfigDict(frozen=True)

    x1: float
    y1: float
    x2: float
    y2: float

    @model_validator(mode="after")
    def _validate_box(self) -> "BoundingBox":
        if self.x2 <= self.x1 or self.y2 <= self.y1:
            raise ValueError("Bounding box must satisfy x2 > x1 and y2 > y1.")
        return self

    @property
    def width(self) -> float:
        """Box width in pixels."""
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        """Box height in pixels."""
        return self.y2 - self.y1

    @property
    def area(self) -> float:
        """Box area in square pixels."""
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        """``(x, y)`` coordinates of the box center."""
        return (self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2


class Detection(BaseModel):
    """A single detected object within one video frame.

    Attributes:
        class_name: Detected object class (e.g. ``"player"``, ``"ball"``).
        confidence: Model confidence score in ``[0.0, 1.0]``.
        bounding_box: Pixel-space bounding box of the detection.
    """

    model_config = ConfigDict(frozen=True)

    class_name: str
    confidence: float = Field(ge=0.0, le=1.0)
    bounding_box: BoundingBox


__all__ = ["BoundingBox", "Detection"]
