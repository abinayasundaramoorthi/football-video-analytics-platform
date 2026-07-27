"""Abstract interface (port) for object detection engines.

Concrete implementations (e.g. an Ultralytics YOLO-backed detector) will be
provided in a later phase under ``src/detection``. Nothing here contains
algorithmic logic; this module defines the *contract* that any detector
must satisfy so the rest of the system (services, API, dashboard) can
depend on the abstraction rather than a specific model or library.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List

import numpy as np

from src.schemas.detection import Detection


class Detector(ABC):
    """Contract for any object-detection engine used by the platform.

    Implementations are expected to be stateful only with respect to model
    loading (weights, device placement); they must not hold per-video or
    per-frame mutable state between calls to :meth:`detect`.
    """

    @abstractmethod
    def load(self) -> None:
        """Load model weights and prepare the detector for inference.

        Raises:
            ModelLoadError: If the model weights cannot be loaded.
        """
        raise NotImplementedError

    @abstractmethod
    def detect(self, frame: np.ndarray) -> List[Detection]:
        """Run detection on a single frame.

        Args:
            frame: A single BGR image frame, shape ``(H, W, 3)``.

        Returns:
            A list of :class:`~src.schemas.detection.Detection` objects
            found in the frame.

        Raises:
            DetectionError: If inference fails.
        """
        raise NotImplementedError

    @abstractmethod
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
        raise NotImplementedError


__all__ = ["Detector"]
