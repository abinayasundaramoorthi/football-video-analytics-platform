"""Input validation for the detection pipeline.

Centralizes the checks that must pass before any video/image is handed to
the (comparatively expensive) detection services, so failures are reported
immediately with a clear, structured error rather than surfacing deep
inside OpenCV or Ultralytics.
"""

from __future__ import annotations

from pathlib import Path
from typing import List

from src.config.settings import Settings
from src.exceptions import ValidationError
from src.utils.logger import get_logger
from src.utils.validators import validate_file_exists, validate_video_extension

logger = get_logger(__name__)

#: Image extensions accepted by the detection pipeline.
SUPPORTED_IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

#: Files at or below this raw size are almost certainly corrupted/empty,
#: not real media. Deliberately compared against the *raw* byte count
#: (not the 2-decimal-place ``file_size_mb`` helper) so small-but-legitimate
#: files aren't misclassified as empty due to rounding.
_MIN_PLAUSIBLE_FILE_SIZE_BYTES = 1024


class DetectionValidator:
    """Validates video/image inputs before they enter the detection pipeline.

    Args:
        settings: The active application settings (used for the configured
            list of supported video formats).
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def validate_video(self, video_path: Path) -> Path:
        """Validate that ``video_path`` is a plausible, supported video file.

        Args:
            video_path: Path to the candidate video file.

        Returns:
            The validated path, unchanged.

        Raises:
            ValidationError: If the file is missing, has an unsupported
                extension, or is implausibly small.
        """
        validate_file_exists(video_path, field_name="video_path")
        validate_video_extension(video_path, self._settings.video.supported_formats)
        self._validate_not_empty(video_path)
        logger.debug("Video input validated: {path}", path=str(video_path))
        return video_path

    def validate_image(self, image_path: Path) -> Path:
        """Validate that ``image_path`` is a plausible, supported image file.

        Args:
            image_path: Path to the candidate image file.

        Returns:
            The validated path, unchanged.

        Raises:
            ValidationError: If the file is missing, has an unsupported
                extension, or is implausibly small.
        """
        validate_file_exists(image_path, field_name="image_path")
        if image_path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
            raise ValidationError(
                f"Unsupported image format '{image_path.suffix}'. "
                f"Expected one of {SUPPORTED_IMAGE_EXTENSIONS}.",
                details={"path": str(image_path), "suffix": image_path.suffix},
            )
        self._validate_not_empty(image_path)
        logger.debug("Image input validated: {path}", path=str(image_path))
        return image_path

    def validate_image_folder(self, folder_path: Path) -> List[Path]:
        """Validate a folder exists and contains at least one supported image.

        Args:
            folder_path: Directory to validate.

        Returns:
            The list of valid image paths discovered in the folder.

        Raises:
            ValidationError: If the folder does not exist or contains no
                supported images.
        """
        if not folder_path.is_dir():
            raise ValidationError(
                f"Image folder does not exist: {folder_path}",
                details={"path": str(folder_path)},
            )

        image_paths = sorted(
            entry
            for entry in folder_path.iterdir()
            if entry.is_file() and entry.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
        )
        if not image_paths:
            raise ValidationError(
                f"No supported images found in folder: {folder_path}",
                details={
                    "path": str(folder_path),
                    "supported_extensions": list(SUPPORTED_IMAGE_EXTENSIONS),
                },
            )
        return image_paths

    @staticmethod
    def _validate_not_empty(path: Path) -> None:
        """Reject implausibly small files that are likely corrupted/empty."""
        size_bytes = path.stat().st_size
        if size_bytes < _MIN_PLAUSIBLE_FILE_SIZE_BYTES:
            raise ValidationError(
                f"File appears to be empty or corrupted: {path}",
                details={"path": str(path), "size_bytes": size_bytes},
            )


__all__ = ["DetectionValidator", "SUPPORTED_IMAGE_EXTENSIONS"]
