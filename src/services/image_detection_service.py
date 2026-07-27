"""Image detection service: single-image and batch-folder detection use cases."""

from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np

from src.config.settings import Settings
from src.detection.annotator import DetectionAnnotator
from src.detection.image_loader import ImageLoader
from src.schemas.detection_result import FrameDetectionResult
from src.services.detection_service import DetectionService
from src.services.detection_validator import DetectionValidator
from src.utils.filesystem import ensure_directory, safe_filename
from src.utils.helpers import timestamp_slug
from src.utils.image import write_image
from src.utils.logger import get_logger

logger = get_logger(__name__)

#: Default FPS recorded on results for standalone images, which have no
#: intrinsic frame rate of their own.
_STANDALONE_IMAGE_FPS = 1.0


class ImageDetectionService:
    """Runs detection on standalone images and image folders.

    Args:
        settings: The active application settings.
        detection_service: The underlying frame-level detection service.
        validator: Validates image/folder inputs before processing.
        annotator: Renders detection overlays for saved annotated images.
    """

    def __init__(
        self,
        settings: Settings,
        detection_service: DetectionService,
        validator: DetectionValidator,
        annotator: DetectionAnnotator,
    ) -> None:
        self._settings = settings
        self._detection_service = detection_service
        self._validator = validator
        self._annotator = annotator
        self._loader = ImageLoader()

    def process_image(
        self, image_path: Path, *, save_annotated: bool | None = None
    ) -> FrameDetectionResult:
        """Run detection on a single image.

        Args:
            image_path: Path to the image file.
            save_annotated: Whether to save an annotated copy of the image
                to ``output.annotated_image_dir``. Defaults to the
                configured ``output.save_annotated_image`` flag.

        Returns:
            The :class:`~src.schemas.detection_result.FrameDetectionResult`
            for this image.

        Raises:
            ValidationError: If the image fails input validation.
            DetectionError: If detection inference fails.
        """
        self._validator.validate_image(image_path)
        image = self._loader.load_single(image_path)

        result = self._detection_service.detect_frame(
            frame=image,
            frame_number=0,
            timestamp_seconds=0.0,
            fps=_STANDALONE_IMAGE_FPS,
        )

        should_save = (
            self._settings.output.save_annotated_image if save_annotated is None else save_annotated
        )
        if should_save:
            self._save_annotated_image(image, result, image_path.stem)

        logger.info(
            "Processed image | path={path} detections={count}",
            path=str(image_path),
            count=len(result.detections),
        )
        return result

    def process_folder(
        self, folder_path: Path, *, save_annotated: bool | None = None
    ) -> List[FrameDetectionResult]:
        """Run detection on every supported image in a folder.

        Args:
            folder_path: Directory containing images to process.
            save_annotated: Whether to save annotated copies of each image.
                Defaults to the configured ``output.save_annotated_image``
                flag.

        Returns:
            One :class:`~src.schemas.detection_result.FrameDetectionResult`
            per processed image, in filename order.

        Raises:
            ValidationError: If the folder fails input validation.
            DetectionError: If detection inference fails for any image.
        """
        image_paths = self._validator.validate_image_folder(folder_path)
        results: List[FrameDetectionResult] = []

        for index, image_path in enumerate(image_paths):
            image = self._loader.load_single(image_path)
            result = self._detection_service.detect_frame(
                frame=image,
                frame_number=index,
                timestamp_seconds=0.0,
                fps=_STANDALONE_IMAGE_FPS,
            )
            should_save = (
                self._settings.output.save_annotated_image
                if save_annotated is None
                else save_annotated
            )
            if should_save:
                self._save_annotated_image(image, result, image_path.stem)
            results.append(result)

        logger.info(
            "Processed image folder | path={path} images={count} total_detections={total}",
            path=str(folder_path),
            count=len(results),
            total=sum(r.detection_count for r in results),
        )
        return results

    def _save_annotated_image(
        self, image: np.ndarray, result: FrameDetectionResult, base_name: str
    ) -> Path:
        """Render and persist an annotated copy of ``image``."""
        annotated = self._annotator.annotate_frame(image, result.detections)
        output_dir = ensure_directory(self._settings.output.resolved("annotated_image_dir"))
        filename = safe_filename(f"{base_name}_{timestamp_slug()}.jpg")
        output_path = output_dir / filename
        write_image(output_path, annotated)
        return output_path


__all__ = ["ImageDetectionService"]
