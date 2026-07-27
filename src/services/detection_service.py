"""Core detection service: runs one frame through a ``Detector`` and packages the result.

This is the lowest-level orchestration service - it knows nothing about
videos, images, or files, only about turning a single frame (plus timing
and identity metadata) into a
:class:`~src.schemas.detection_result.FrameDetectionResult`.
:class:`~src.services.image_detection_service.ImageDetectionService` and
:class:`~src.services.video_detection_service.VideoDetectionService` build
on top of it.
"""

from __future__ import annotations

import time
from typing import List

import numpy as np

from src.core.interfaces.detector import Detector
from src.schemas.detection_result import FrameDetectionResult
from src.utils.logger import get_logger

logger = get_logger(__name__)


class DetectionService:
    """Runs detection on individual frames and assembles structured results.

    Args:
        detector: A concrete :class:`~src.core.interfaces.detector.Detector`
            implementation (e.g.
            :class:`~src.detection.yolo_detector.YOLODetector`), injected
            rather than constructed here so the service stays testable with
            a mock detector.
        model_name: Human-readable model identifier recorded on every
            result (e.g. the resolved weights path/name).
    """

    def __init__(self, detector: Detector, model_name: str) -> None:
        self._detector = detector
        self._model_name = model_name

    @property
    def model_name(self) -> str:
        """The human-readable model identifier recorded on every result."""
        return self._model_name

    def detect_frame(
        self,
        frame: np.ndarray,
        frame_number: int,
        timestamp_seconds: float,
        fps: float,
    ) -> FrameDetectionResult:
        """Run detection on a single frame and package a structured result.

        Args:
            frame: BGR frame image, shape ``(H, W, 3)``.
            frame_number: Zero-based index of this frame within its source.
            timestamp_seconds: Playback timestamp of this frame, in seconds.
            fps: Frames-per-second of the source (video or configured
                default for images).

        Returns:
            A :class:`~src.schemas.detection_result.FrameDetectionResult`
            with detections, timing, and metadata populated.

        Raises:
            DetectionError: If the underlying detector fails.
        """
        height, width = frame.shape[:2]
        start_time = time.perf_counter()
        detections = self._detector.detect(frame)
        inference_time_ms = (time.perf_counter() - start_time) * 1000

        logger.debug(
            "Frame {frame_number} detected | objects={count} inference_ms={ms:.2f}",
            frame_number=frame_number,
            count=len(detections),
            ms=inference_time_ms,
        )

        return FrameDetectionResult(
            frame_number=frame_number,
            timestamp_seconds=timestamp_seconds,
            fps=fps,
            image_width=width,
            image_height=height,
            model_name=self._model_name,
            inference_time_ms=inference_time_ms,
            detections=detections,
        )

    def detect_frame_batch(
        self,
        frames: List[np.ndarray],
        frame_numbers: List[int],
        timestamps_seconds: List[float],
        fps: float,
    ) -> List[FrameDetectionResult]:
        """Run detection on a batch of frames and package structured results.

        Args:
            frames: BGR frame images.
            frame_numbers: Frame indices corresponding to each entry in
                ``frames`` (same order/length).
            timestamps_seconds: Timestamps corresponding to each entry in
                ``frames`` (same order/length).
            fps: Frames-per-second of the source.

        Returns:
            A list of :class:`~src.schemas.detection_result.FrameDetectionResult`,
            one per input frame, in the same order.

        Raises:
            DetectionError: If the underlying detector fails for the batch.
        """
        if not (len(frames) == len(frame_numbers) == len(timestamps_seconds)):
            raise ValueError(
                "frames, frame_numbers, and timestamps_seconds must be the same length."
            )
        if not frames:
            return []

        start_time = time.perf_counter()
        batch_detections = self._detector.detect_batch(frames)
        total_inference_time_ms = (time.perf_counter() - start_time) * 1000
        per_frame_inference_ms = total_inference_time_ms / len(frames)

        results: List[FrameDetectionResult] = []
        for frame, frame_number, timestamp, detections in zip(
            frames, frame_numbers, timestamps_seconds, batch_detections
        ):
            height, width = frame.shape[:2]
            results.append(
                FrameDetectionResult(
                    frame_number=frame_number,
                    timestamp_seconds=timestamp,
                    fps=fps,
                    image_width=width,
                    image_height=height,
                    model_name=self._model_name,
                    inference_time_ms=per_frame_inference_ms,
                    detections=detections,
                )
            )

        logger.debug(
            "Batch detected | size={size} total_inference_ms={ms:.2f}",
            size=len(frames),
            ms=total_inference_time_ms,
        )
        return results


__all__ = ["DetectionService"]
