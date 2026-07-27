"""Application services: orchestrate use cases across domain modules.

Phase 2 introduces the detection service layer:

* ``detection_service``        - frame-level detection orchestration.
* ``image_detection_service``  - single-image / batch-folder use cases.
* ``video_detection_service``  - end-to-end video processing use cases.
* ``detection_validator``      - input validation shared by the above.
* ``prediction_exporter``      - JSON/CSV export of detection results.
* ``detection_statistics``     - aggregate detection statistics.
* ``detection_factory``        - composition root wiring the services above.

The API and dashboard layers depend on services, never on domain modules
(``src.detection``) directly, so that presentation logic stays decoupled
from orchestration logic. Future phases (tracking, formation, analytics)
will add their own service modules following the same pattern.
"""

from src.services.detection_factory import (
    DetectionServices,
    build_detection_services,
    get_detection_services,
)
from src.services.detection_service import DetectionService
from src.services.detection_statistics import DetectionStatistics
from src.services.detection_validator import DetectionValidator
from src.services.image_detection_service import ImageDetectionService
from src.services.job_registry import JobRegistry, get_job_registry
from src.services.prediction_exporter import PredictionExporter
from src.services.video_detection_service import VideoDetectionService

__all__ = [
    "DetectionServices",
    "build_detection_services",
    "get_detection_services",
    "DetectionService",
    "DetectionStatistics",
    "DetectionValidator",
    "ImageDetectionService",
    "JobRegistry",
    "get_job_registry",
    "PredictionExporter",
    "VideoDetectionService",
]
