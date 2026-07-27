"""Image utility helpers built on top of OpenCV and NumPy.

Like :mod:`src.utils.video`, this module deliberately contains no
computer-vision *algorithms* - only generic I/O and array manipulation
helpers that detection/tracking/visualization modules will build on.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.exceptions import ValidationError, VideoProcessingError
from src.utils.logger import get_logger

logger = get_logger(__name__)


def read_image(path: Path) -> np.ndarray:
    """Read an image file into a BGR NumPy array.

    Args:
        path: Path to the image file.

    Returns:
        The image as an ``(H, W, 3)`` BGR ``uint8`` array.

    Raises:
        VideoProcessingError: If the image cannot be read/decoded.
    """
    if not path.is_file():
        raise ValidationError(
            f"Image file does not exist: {path}",
            details={"path": str(path)},
        )

    image = cv2.imread(str(path))
    if image is None:
        raise VideoProcessingError(
            f"Failed to decode image file: {path}",
            details={"path": str(path)},
        )
    return image


def write_image(path: Path, image: np.ndarray) -> Path:
    """Write a BGR NumPy array to disk as an image file.

    Args:
        path: Destination path (parent directory must exist).
        image: The image array to write.

    Returns:
        The path the image was written to.

    Raises:
        VideoProcessingError: If OpenCV fails to encode/write the image.
    """
    success = cv2.imwrite(str(path), image)
    if not success:
        raise VideoProcessingError(
            f"Failed to write image file: {path}",
            details={"path": str(path)},
        )
    logger.debug("Wrote image to {path}", path=str(path))
    return path


def resize_image(image: np.ndarray, width: int, height: int) -> np.ndarray:
    """Resize an image to the given dimensions using area interpolation.

    Args:
        image: Source image array.
        width: Target width in pixels.
        height: Target height in pixels.

    Returns:
        The resized image array.

    Raises:
        ValidationError: If ``width`` or ``height`` are non-positive.
    """
    if width <= 0 or height <= 0:
        raise ValidationError(
            f"width and height must be positive, got width={width}, height={height}.",
            details={"width": width, "height": height},
        )
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)


def bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    """Convert a BGR image (OpenCV convention) to RGB (Matplotlib/PIL convention).

    Args:
        image: Source BGR image array.

    Returns:
        The equivalent RGB image array.
    """
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


__all__ = ["read_image", "write_image", "resize_image", "bgr_to_rgb"]
