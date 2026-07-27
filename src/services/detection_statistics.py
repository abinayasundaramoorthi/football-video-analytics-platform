"""Computes summary statistics from detection pipeline results.

Kept separate from the detection services so that "what happened" (running
detection) and "what does it mean in aggregate" (statistics) can evolve
independently - e.g. new statistics can be added here without touching the
video/image processing loops.
"""

from __future__ import annotations

from typing import Dict, List

from src.schemas.detection_result import (
    DetectionSummary,
    FrameDetectionResult,
    VideoDetectionResult,
)
from src.utils.helpers import safe_divide


class DetectionStatistics:
    """Computes aggregate detection statistics from per-frame results."""

    def summarize(self, frame_results: List[FrameDetectionResult]) -> DetectionSummary:
        """Compute aggregate statistics over a list of frame results.

        Args:
            frame_results: Per-frame detection results (from a processed
                video, image batch, or single image).

        Returns:
            A populated :class:`~src.schemas.detection_result.DetectionSummary`.
        """
        detections_per_class: Dict[str, int] = {}
        total_detections = 0
        total_confidence = 0.0
        total_inference_time_ms = 0.0
        max_detections_in_single_frame = 0

        for frame_result in frame_results:
            frame_detection_count = frame_result.detection_count
            max_detections_in_single_frame = max(
                max_detections_in_single_frame, frame_detection_count
            )
            total_inference_time_ms += frame_result.inference_time_ms

            for detection in frame_result.detections:
                total_detections += 1
                total_confidence += detection.confidence
                detections_per_class[detection.class_name] = (
                    detections_per_class.get(detection.class_name, 0) + 1
                )

        total_frames = len(frame_results)

        return DetectionSummary(
            total_frames=total_frames,
            total_detections=total_detections,
            detections_per_class=detections_per_class,
            average_detections_per_frame=safe_divide(total_detections, total_frames),
            average_confidence=safe_divide(total_confidence, total_detections),
            average_inference_time_ms=safe_divide(total_inference_time_ms, total_frames),
            max_detections_in_single_frame=max_detections_in_single_frame,
        )

    def summarize_video(self, result: VideoDetectionResult) -> DetectionSummary:
        """Compute aggregate statistics for a full video detection result.

        Args:
            result: The video detection result to summarize.

        Returns:
            A populated :class:`~src.schemas.detection_result.DetectionSummary`.
        """
        return self.summarize(result.frame_results)


__all__ = ["DetectionStatistics"]
