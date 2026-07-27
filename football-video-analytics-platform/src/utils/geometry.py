"""Geometry utilities for detection pre/post-processing.

Covers letterbox resizing (used to feed fixed-size, aspect-ratio-preserved
frames into YOLO) and coordinate conversions between different bounding-box
representations (``xyxy`` used by :class:`~src.schemas.detection.BoundingBox`
and ``xywh``/center-format used by some downstream consumers).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from src.exceptions import ValidationError


@dataclass(frozen=True)
class LetterboxTransform:
    """Parameters describing a letterbox resize, needed to invert it.

    Attributes:
        scale: Uniform scale factor applied to the original image.
        pad_x: Horizontal padding (pixels) added to each side.
        pad_y: Vertical padding (pixels) added to each side.
        original_width: Width of the source image before letterboxing.
        original_height: Height of the source image before letterboxing.
    """

    scale: float
    pad_x: float
    pad_y: float
    original_width: int
    original_height: int


def letterbox(
    image: np.ndarray,
    target_size: int,
    color: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, LetterboxTransform]:
    """Resize an image to a square canvas while preserving aspect ratio.

    The image is scaled to fit within ``(target_size, target_size)`` and the
    remaining space is padded with ``color``, matching the preprocessing
    convention used by YOLO-family models.

    Args:
        image: Source BGR image, shape ``(H, W, 3)``.
        target_size: Side length of the square output canvas, in pixels.
        color: BGR padding color.

    Returns:
        A tuple of ``(letterboxed_image, transform)`` where ``transform``
        contains everything needed to map coordinates back to the original
        image via :func:`undo_letterbox_coords`.

    Raises:
        ValidationError: If ``target_size`` is non-positive.
    """
    if target_size <= 0:
        raise ValidationError(
            f"target_size must be positive, got {target_size}.",
            details={"target_size": target_size},
        )

    original_height, original_width = image.shape[:2]
    scale = min(target_size / original_width, target_size / original_height)
    new_width = round(original_width * scale)
    new_height = round(original_height * scale)

    resized = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_LINEAR)

    pad_x = (target_size - new_width) / 2
    pad_y = (target_size - new_height) / 2

    top, bottom = int(round(pad_y - 0.1)), int(round(pad_y + 0.1))
    left, right = int(round(pad_x - 0.1)), int(round(pad_x + 0.1))

    canvas = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color
    )

    transform = LetterboxTransform(
        scale=scale,
        pad_x=pad_x,
        pad_y=pad_y,
        original_width=original_width,
        original_height=original_height,
    )
    return canvas, transform


def undo_letterbox_coords(
    x1: float, y1: float, x2: float, y2: float, transform: LetterboxTransform
) -> tuple[float, float, float, float]:
    """Map a bounding box from letterboxed-image space back to original-image space.

    Args:
        x1: Left edge in letterboxed-image pixel coordinates.
        y1: Top edge in letterboxed-image pixel coordinates.
        x2: Right edge in letterboxed-image pixel coordinates.
        y2: Bottom edge in letterboxed-image pixel coordinates.
        transform: The :class:`LetterboxTransform` produced by
            :func:`letterbox` for the corresponding image.

    Returns:
        The bounding box coordinates in the original image's pixel space,
        clamped to the original image bounds.
    """
    orig_x1 = (x1 - transform.pad_x) / transform.scale
    orig_y1 = (y1 - transform.pad_y) / transform.scale
    orig_x2 = (x2 - transform.pad_x) / transform.scale
    orig_y2 = (y2 - transform.pad_y) / transform.scale

    orig_x1 = max(0.0, min(orig_x1, transform.original_width))
    orig_y1 = max(0.0, min(orig_y1, transform.original_height))
    orig_x2 = max(0.0, min(orig_x2, transform.original_width))
    orig_y2 = max(0.0, min(orig_y2, transform.original_height))

    return orig_x1, orig_y1, orig_x2, orig_y2


def xyxy_to_xywh(x1: float, y1: float, x2: float, y2: float) -> tuple[float, float, float, float]:
    """Convert ``(x1, y1, x2, y2)`` corner coordinates to ``(cx, cy, w, h)``.

    Args:
        x1: Left edge.
        y1: Top edge.
        x2: Right edge.
        y2: Bottom edge.

    Returns:
        A tuple ``(center_x, center_y, width, height)``.
    """
    width = x2 - x1
    height = y2 - y1
    return x1 + width / 2, y1 + height / 2, width, height


def xywh_to_xyxy(
    center_x: float, center_y: float, width: float, height: float
) -> tuple[float, float, float, float]:
    """Convert ``(cx, cy, w, h)`` coordinates to ``(x1, y1, x2, y2)`` corners.

    Args:
        center_x: Box center x-coordinate.
        center_y: Box center y-coordinate.
        width: Box width.
        height: Box height.

    Returns:
        A tuple ``(x1, y1, x2, y2)``.
    """
    return (
        center_x - width / 2,
        center_y - height / 2,
        center_x + width / 2,
        center_y + height / 2,
    )


__all__ = [
    "LetterboxTransform",
    "letterbox",
    "undo_letterbox_coords",
    "xyxy_to_xywh",
    "xywh_to_xyxy",
]
