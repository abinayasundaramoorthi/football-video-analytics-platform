"""Schemas describing the structured output of the detection pipeline.

These models sit one level above :class:`~src.schemas.detection.Detection`:
they attach the frame/video-level metadata (frame number, timestamp, fps,
inference timing, model identity) that the detection services produce
around a list of raw detections, and are what gets serialized to JSON/CSV
and returned by the API.
"""

from __future__ import annotations

from pathlib import Path
from typing import List

from pydantic import BaseModel, ConfigDict, Field, computed_field

from src.schemas.detection import Detection


class FrameDetectionResult(BaseModel):
    """Detection results for a single frame or standalone image.

    Attributes:
        frame_number: Zero-based index of the frame within its source video
            (always ``0`` for a standalone image).
        timestamp_seconds: Playback timestamp of the frame, in seconds.
        fps: Frames-per-second of the source video at the time of capture
            (or the configured default for standalone images).
        image_width: Width of the source frame/image, in pixels.
        image_height: Height of the source frame/image, in pixels.
        model_name: Name/identifier of the model that produced these
            detections (e.g. ``"yolov8n"``, or a custom weights filename).
        inference_time_ms: Wall-clock time spent on model inference for
            this frame, in milliseconds.
        detections: The detected objects found in this frame.
    """

    model_config = ConfigDict(frozen=True)

    frame_number: int = Field(ge=0)
    timestamp_seconds: float = Field(ge=0.0)
    fps: float = Field(gt=0)
    image_width: int = Field(gt=0)
    image_height: int = Field(gt=0)
    model_name: str
    inference_time_ms: float = Field(ge=0.0)
    detections: List[Detection] = Field(default_factory=list)

    @computed_field  # type: ignore[misc]
    @property
    def detection_count(self) -> int:
        """Number of objects detected in this frame."""
        return len(self.detections)

    def count_by_class(self) -> dict[str, int]:
        """Return a mapping of class name to detection count for this frame."""
        counts: dict[str, int] = {}
        for detection in self.detections:
            counts[detection.class_name] = counts.get(detection.class_name, 0) + 1
        return counts


class VideoDetectionResult(BaseModel):
    """Aggregate detection results for an entire processed video.

    Attributes:
        video_path: Path to the source video that was processed.
        model_name: Name/identifier of the model used for detection.
        total_frames: Total number of frames processed (after frame
            skipping is applied, if configured).
        fps: Frames-per-second of the source video.
        duration_seconds: Total duration of the source video, in seconds.
        processing_time_seconds: Total wall-clock time spent processing the
            video end-to-end (I/O + inference + annotation).
        frame_results: Per-frame detection results, in chronological order.
        annotated_video_path: Path to the exported annotated video, if one
            was generated.
        json_export_path: Path to the exported JSON predictions file, if
            one was generated.
        csv_export_path: Path to the exported CSV predictions file, if one
            was generated.
    """

    model_config = ConfigDict(frozen=True)

    video_path: Path
    model_name: str
    total_frames: int = Field(ge=0)
    fps: float = Field(gt=0)
    duration_seconds: float = Field(ge=0.0)
    processing_time_seconds: float = Field(ge=0.0)
    frame_results: List[FrameDetectionResult] = Field(default_factory=list)
    annotated_video_path: Path | None = None
    json_export_path: Path | None = None
    csv_export_path: Path | None = None

    @computed_field  # type: ignore[misc]
    @property
    def total_detections(self) -> int:
        """Total number of detections across every processed frame."""
        return sum(frame.detection_count for frame in self.frame_results)

    @computed_field  # type: ignore[misc]
    @property
    def average_inference_time_ms(self) -> float:
        """Average per-frame inference time, in milliseconds."""
        if not self.frame_results:
            return 0.0
        return sum(frame.inference_time_ms for frame in self.frame_results) / len(
            self.frame_results
        )

    @computed_field  # type: ignore[misc]
    @property
    def processing_fps(self) -> float:
        """Effective processing throughput, in frames processed per second."""
        if self.processing_time_seconds <= 0:
            return 0.0
        return self.total_frames / self.processing_time_seconds


class DetectionSummary(BaseModel):
    """Aggregate statistics computed over a set of detection results.

    Attributes:
        total_frames: Number of frames the statistics were computed over.
        total_detections: Total number of detections across all frames.
        detections_per_class: Detection count broken down by class name.
        average_detections_per_frame: Mean number of detections per frame.
        average_confidence: Mean confidence score across all detections.
        average_inference_time_ms: Mean per-frame inference time.
        max_detections_in_single_frame: The busiest frame's detection count.
    """

    total_frames: int = Field(ge=0)
    total_detections: int = Field(ge=0)
    detections_per_class: dict[str, int] = Field(default_factory=dict)
    average_detections_per_frame: float = Field(ge=0.0)
    average_confidence: float = Field(ge=0.0, le=1.0)
    average_inference_time_ms: float = Field(ge=0.0)
    max_detections_in_single_frame: int = Field(ge=0)


__all__ = ["FrameDetectionResult", "VideoDetectionResult", "DetectionSummary"]
