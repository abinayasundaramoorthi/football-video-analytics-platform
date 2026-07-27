"""Ultralytics YOLO-backed object detector.

Concrete implementation of :class:`~src.core.interfaces.detector.Detector`.
This is the only module in the platform that imports ``ultralytics``
directly - everything else depends on the abstract ``Detector`` interface,
so this library could be swapped out (e.g. for an ONNX Runtime backend)
without touching services, the API, or the dashboard.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, List

import numpy as np

from src.config.settings import DetectionSettings, PathSettings
from src.core.interfaces.detector import Detector
from src.detection.class_mapper import ClassMapper
from src.exceptions import DetectionError, ModelLoadError
from src.schemas.detection import BoundingBox, Detection
from src.utils.logger import get_logger
from src.utils.timing import Timer

if TYPE_CHECKING:
    from ultralytics.engine.results import Results

logger = get_logger(__name__)

#: Ultralytics model filenames available per configured variant. These are
#: standard COCO-pretrained checkpoints that Ultralytics auto-downloads on
#: first use if not already cached locally; a football-specific fine-tune
#: (e.g. from Roboflow) should be supplied via `weights_path` instead.
VARIANT_WEIGHTS: dict[str, str] = {
    "yolov8n": "yolov8n.pt",
    "yolov8s": "yolov8s.pt",
    "yolov8m": "yolov8m.pt",
    "yolov8l": "yolov8l.pt",
    "yolov8x": "yolov8x.pt",
}


def resolve_weights_path(detection_settings: DetectionSettings, paths: PathSettings) -> str:
    """Determine which weights file/name to load, per the precedence rules.

    Precedence (highest to lowest):
        1. ``detection.weights_path`` if explicitly set - resolved relative
           to ``paths.weights_dir`` unless already absolute or a bare
           Ultralytics model name (e.g. ``"yolov8n.pt"``).
        2. ``VARIANT_WEIGHTS[detection.model_variant]``, resolved relative
           to ``paths.weights_dir`` if a local file exists there, otherwise
           passed through as a bare Ultralytics model name (auto-download).

    Args:
        detection_settings: The active detection configuration section.
        paths: The active path configuration section.

    Returns:
        A path or model-name string suitable for ``ultralytics.YOLO(...)``.

    Raises:
        ModelLoadError: If ``model_variant`` is not a recognized variant and
            no explicit ``weights_path`` was provided.
    """
    weights_dir = paths.resolved("weights_dir")

    if detection_settings.weights_path:
        candidate = Path(detection_settings.weights_path)
        if candidate.is_absolute():
            return str(candidate)
        local_candidate = weights_dir / candidate
        if local_candidate.is_file():
            return str(local_candidate)
        # Not found locally - treat as a bare Ultralytics model name.
        return detection_settings.weights_path

    if detection_settings.model_variant not in VARIANT_WEIGHTS:
        raise ModelLoadError(
            f"Unknown model_variant '{detection_settings.model_variant}'. "
            f"Expected one of {sorted(VARIANT_WEIGHTS)}.",
            details={"model_variant": detection_settings.model_variant},
        )

    default_filename = VARIANT_WEIGHTS[detection_settings.model_variant]
    local_candidate = weights_dir / default_filename
    if local_candidate.is_file():
        return str(local_candidate)

    return default_filename


def resolve_device(configured_device: str) -> str:
    """Resolve a configured device string ("auto"/"cpu"/"cuda"/...) to a concrete device.

    Args:
        configured_device: Value of ``detection.device`` from configuration.

    Returns:
        ``"cuda"`` if ``configured_device in {"auto", "cuda", "gpu"}`` and a
        CUDA device is available, otherwise ``"cpu"``. Any other explicit
        value (e.g. ``"cuda:1"``, ``"mps"``) is passed through unchanged.
    """
    normalized = configured_device.strip().lower()

    if normalized not in {"auto", "cuda", "gpu"}:
        return configured_device

    try:
        import torch

        if torch.cuda.is_available():
            logger.info("CUDA GPU detected - using device 'cuda'.")
            return "cuda"
    except ImportError:  # pragma: no cover - torch is a hard dependency in prod
        logger.warning("PyTorch is not installed; falling back to CPU.")

    if normalized in {"cuda", "gpu"}:
        logger.warning(
            "Device '{configured}' was requested but no CUDA GPU is available; "
            "falling back to CPU.",
            configured=configured_device,
        )
    else:
        logger.info("No CUDA GPU detected - using device 'cpu'.")

    return "cpu"


class YOLODetector(Detector):
    """Football object detector backed by an Ultralytics YOLO model.

    Detects players, goalkeepers, referees, and the ball, mapping the
    underlying model's raw class names onto the platform's canonical
    :class:`~src.utils.constants.DetectionClass` values via
    :class:`~src.detection.class_mapper.ClassMapper`.

    Args:
        detection_settings: The active ``detection`` configuration section.
        paths: The active ``paths`` configuration section (used to resolve
            local weights files).
    """

    def __init__(self, detection_settings: DetectionSettings, paths: PathSettings) -> None:
        self._settings = detection_settings
        self._paths = paths
        self._class_mapper = ClassMapper(detection_settings.class_mapping)
        self._model = None
        self._device = resolve_device(detection_settings.device)
        self._model_identifier = detection_settings.weights_path or detection_settings.model_variant

    @property
    def is_loaded(self) -> bool:
        """Whether the underlying model weights have been loaded."""
        return self._model is not None

    @property
    def model_name(self) -> str:
        """A human-readable identifier for the currently configured model."""
        return self._model_identifier

    def load(self) -> None:
        """Load YOLO model weights onto the resolved device.

        Raises:
            ModelLoadError: If the weights cannot be located or loaded, or
                if the ``ultralytics`` package is not installed.
        """
        weights_path = resolve_weights_path(self._settings, self._paths)

        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ModelLoadError(
                "The 'ultralytics' package is required to run detection but is "
                "not installed. Install project dependencies via "
                "`poetry install` or `pip install -r requirements.txt`.",
                details={"weights_path": weights_path},
            ) from exc

        try:
            with Timer(f"load_model[{weights_path}]"):
                self._model = YOLO(weights_path)
                self._model.to(self._device)
        except Exception as exc:  # re-raised as a domain exception
            raise ModelLoadError(
                f"Failed to load YOLO model weights from '{weights_path}'.",
                details={"weights_path": weights_path, "device": self._device, "error": str(exc)},
            ) from exc

        logger.info(
            "YOLO model loaded | weights={weights} device={device} "
            "half_precision={half} image_size={size}",
            weights=weights_path,
            device=self._device,
            half=self._settings.half_precision,
            size=self._settings.image_size,
        )
        self._model_identifier = weights_path

    def _ensure_loaded(self) -> None:
        if not self.is_loaded:
            self.load()

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """Run detection on a single frame.

        Args:
            frame: A single BGR image frame, shape ``(H, W, 3)``.

        Returns:
            A list of :class:`~src.schemas.detection.Detection` objects
            found in the frame, filtered by the configured confidence
            threshold and (if set) allowed classes.

        Raises:
            DetectionError: If inference fails.
        """
        return self.detect_batch([frame])[0]

    def detect_batch(self, frames: List[np.ndarray]) -> List[List[Detection]]:
        """Run detection on a batch of frames.

        Args:
            frames: A list of BGR image frames.

        Returns:
            A list of per-frame detection lists, in the same order as
            ``frames``.

        Raises:
            DetectionError: If inference fails for any frame in the batch.
        """
        if not frames:
            return []

        self._ensure_loaded()

        try:
            results = self._model.predict(
                source=frames,
                conf=self._settings.confidence_threshold,
                iou=self._settings.iou_threshold,
                imgsz=self._settings.image_size,
                device=self._device,
                half=self._settings.half_precision,
                max_det=self._settings.max_detections,
                verbose=False,
            )
        except Exception as exc:  # re-raised as a domain exception
            raise DetectionError(
                "YOLO inference failed for the current batch.",
                details={
                    "batch_size": len(frames),
                    "device": self._device,
                    "error": str(exc),
                },
            ) from exc

        return [self._parse_result(result) for result in results]

    def _parse_result(self, result: Results) -> List[Detection]:
        """Convert a single ultralytics ``Results`` object into ``Detection`` schemas."""
        detections: List[Detection] = []
        allowed_classes = set(self._settings.classes) if self._settings.classes else None

        boxes = getattr(result, "boxes", None)
        if boxes is None:
            return detections

        for detection_id, box in enumerate(boxes):
            class_id = int(box.cls.item())
            raw_class_name = result.names.get(class_id, str(class_id))
            canonical_class_name = self._class_mapper.map(raw_class_name)

            if allowed_classes is not None and canonical_class_name not in allowed_classes:
                continue

            x1, y1, x2, y2 = (float(coord) for coord in box.xyxy[0].tolist())
            confidence = float(box.conf.item())

            try:
                bounding_box = BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2)
            except ValueError:
                logger.warning(
                    "Discarding degenerate bounding box from model output: "
                    "({x1}, {y1}, {x2}, {y2})",
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                )
                continue

            detections.append(
                Detection(
                    detection_id=detection_id,
                    class_id=class_id,
                    class_name=canonical_class_name,
                    confidence=confidence,
                    bounding_box=bounding_box,
                )
            )

        return detections


__all__ = ["YOLODetector", "resolve_weights_path", "resolve_device", "VARIANT_WEIGHTS"]
