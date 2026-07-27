"""Image loading for the detection pipeline.

Supports both a single image and a folder of images (batch mode), reusing
:mod:`src.utils.image` and :mod:`src.utils.filesystem` for the actual I/O.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator, List

import numpy as np

from src.utils.filesystem import list_files
from src.utils.image import read_image
from src.utils.logger import get_logger

logger = get_logger(__name__)

#: Image extensions accepted by the batch-folder loader.
SUPPORTED_IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


class ImageLoader:
    """Loads a single image or a folder of images for detection."""

    def load_single(self, image_path: Path) -> np.ndarray:
        """Load a single image file.

        Args:
            image_path: Path to the image file.

        Returns:
            The image as a BGR NumPy array.

        Raises:
            ValidationError: If the file does not exist.
            VideoProcessingError: If the image cannot be decoded.
        """
        logger.debug("Loading single image: {path}", path=str(image_path))
        return read_image(image_path)

    def load_folder(self, folder_path: Path) -> Iterator[tuple[Path, np.ndarray]]:
        """Yield ``(path, image)`` pairs for every supported image in a folder.

        Args:
            folder_path: Directory containing images to load (non-recursive).

        Yields:
            Tuples of the image's path and its BGR NumPy array.

        Raises:
            ValidationError: If ``folder_path`` does not exist or is not a
                directory.
        """
        image_paths: List[Path] = list_files(folder_path, extensions=SUPPORTED_IMAGE_EXTENSIONS)
        logger.info(
            "Discovered {count} image(s) in folder: {path}",
            count=len(image_paths),
            path=str(folder_path),
        )
        for image_path in image_paths:
            yield image_path, self.load_single(image_path)


__all__ = ["ImageLoader", "SUPPORTED_IMAGE_EXTENSIONS"]
