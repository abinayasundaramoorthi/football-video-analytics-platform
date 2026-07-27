"""Object detection domain module.

Implements :class:`~src.core.interfaces.detector.Detector` with an
Ultralytics YOLOv8 backend (:class:`~src.detection.yolo_detector.YOLODetector`),
plus the supporting building blocks used by the detection pipeline:

* ``class_mapper``  - maps raw model class names to canonical detection classes.
* ``yolo_detector``  - concrete YOLO-backed ``Detector`` implementation.
* ``annotator``      - draws detection overlays (boxes, labels, HUD) onto frames.
* ``video_loader``   - streams frames/batches from a video file.
* ``image_loader``   - loads single images or a batch folder of images.

Orchestration of these building blocks into complete use cases (process a
video end-to-end, export predictions, ...) lives in ``src/services``, not
here - this package only contains detection-specific logic.
"""

from src.detection.annotator import DetectionAnnotator
from src.detection.class_mapper import ClassMapper
from src.detection.image_loader import ImageLoader
from src.detection.video_loader import VideoFrameLoader
from src.detection.yolo_detector import YOLODetector

__all__ = [
    "DetectionAnnotator",
    "ClassMapper",
    "ImageLoader",
    "VideoFrameLoader",
    "YOLODetector",
]
