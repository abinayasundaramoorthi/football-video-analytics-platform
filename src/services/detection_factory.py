"""Composition root for the detection pipeline's services.

Everywhere the API or dashboard needs a working set of detection services,
it should go through :func:`build_detection_services` rather than
constructing :class:`~src.detection.yolo_detector.YOLODetector` and its
collaborators by hand. This keeps wiring (which concrete detector, which
settings) in exactly one place and makes it trivial to substitute a mock
detector in tests via dependency injection.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from src.config import Settings, get_settings
from src.core.interfaces.detector import Detector
from src.detection.annotator import DetectionAnnotator
from src.detection.yolo_detector import YOLODetector
from src.services.detection_service import DetectionService
from src.services.detection_statistics import DetectionStatistics
from src.services.detection_validator import DetectionValidator
from src.services.image_detection_service import ImageDetectionService
from src.services.prediction_exporter import PredictionExporter
from src.services.video_detection_service import VideoDetectionService


@dataclass(frozen=True)
class DetectionServices:
    """A fully-wired bundle of Phase 2 detection services.

    Attributes:
        detector: The underlying object-detection engine.
        detection_service: Frame-level detection orchestration.
        image_service: Single-image / batch-folder detection use cases.
        video_service: End-to-end video detection use cases.
        exporter: JSON/CSV prediction export.
        statistics: Aggregate detection statistics computation.
        validator: Input validation shared by the image/video services.
    """

    detector: Detector
    detection_service: DetectionService
    image_service: ImageDetectionService
    video_service: VideoDetectionService
    exporter: PredictionExporter
    statistics: DetectionStatistics
    validator: DetectionValidator


def build_detection_services(
    settings: Settings | None = None, detector: Detector | None = None
) -> DetectionServices:
    """Construct a fully-wired :class:`DetectionServices` bundle.

    Args:
        settings: Application settings to wire against. Defaults to
            :func:`src.config.get_settings`.
        detector: An optional pre-built detector (primarily for tests, to
            inject a mock/stub implementation of
            :class:`~src.core.interfaces.detector.Detector`). Defaults to a
            :class:`~src.detection.yolo_detector.YOLODetector` built from
            ``settings``.

    Returns:
        A :class:`DetectionServices` bundle ready for use by the API or
        dashboard layers.
    """
    settings = settings or get_settings()
    detector = detector or YOLODetector(settings.detection, settings.paths)

    model_name = getattr(detector, "model_name", settings.detection.model_variant)
    detection_service = DetectionService(detector=detector, model_name=model_name)
    validator = DetectionValidator(settings)
    annotator = DetectionAnnotator(settings.drawing)

    return DetectionServices(
        detector=detector,
        detection_service=detection_service,
        image_service=ImageDetectionService(settings, detection_service, validator, annotator),
        video_service=VideoDetectionService(settings, detection_service, validator, annotator),
        exporter=PredictionExporter(),
        statistics=DetectionStatistics(),
        validator=validator,
    )


@lru_cache(maxsize=1)
def get_detection_services() -> DetectionServices:
    """Return a process-wide cached :class:`DetectionServices` bundle.

    Caching avoids reloading YOLO weights on every API request; the model
    is loaded lazily on first use (see
    :meth:`~src.detection.yolo_detector.YOLODetector.load`) and then reused.

    Returns:
        The cached :class:`DetectionServices` bundle.
    """
    return build_detection_services()


__all__ = ["DetectionServices", "build_detection_services", "get_detection_services"]
