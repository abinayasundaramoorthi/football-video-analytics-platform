"""Unit tests for src.schemas.detection_result, src.schemas.job, and JobRegistry."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import pytest

from src.exceptions import ValidationError
from src.schemas.detection_result import (
    DetectionSummary,
    FrameDetectionResult,
    VideoDetectionResult,
)
from src.schemas.job import DetectionJob, JobStatus
from src.services.job_registry import JobRegistry

pytestmark = pytest.mark.unit


def _frame_result(frame_number: int, detections) -> FrameDetectionResult:
    return FrameDetectionResult(
        frame_number=frame_number,
        timestamp_seconds=frame_number / 25.0,
        fps=25.0,
        image_width=1280,
        image_height=720,
        model_name="mock",
        inference_time_ms=8.0,
        detections=detections,
    )


class TestFrameDetectionResult:
    """Tests for FrameDetectionResult."""

    def test_detection_count_matches_list_length(self, sample_detections) -> None:
        result = _frame_result(0, sample_detections)

        assert result.detection_count == len(sample_detections)

    def test_count_by_class_tallies_correctly(self, sample_detections) -> None:
        result = _frame_result(0, sample_detections)

        counts = result.count_by_class()

        assert counts == {"player": 1, "goalkeeper": 1, "ball": 1}

    def test_empty_detections_yield_zero_count(self) -> None:
        result = _frame_result(0, [])

        assert result.detection_count == 0
        assert result.count_by_class() == {}


class TestVideoDetectionResult:
    """Tests for VideoDetectionResult."""

    def test_total_detections_sums_across_frames(self, sample_detections) -> None:
        result = VideoDetectionResult(
            video_path=Path("game.mp4"),
            model_name="mock",
            total_frames=2,
            fps=25.0,
            duration_seconds=0.08,
            processing_time_seconds=2.0,
            frame_results=[
                _frame_result(0, sample_detections),
                _frame_result(1, sample_detections[:1]),
            ],
        )

        assert result.total_detections == len(sample_detections) + 1

    def test_processing_fps_is_zero_when_processing_time_is_zero(self) -> None:
        result = VideoDetectionResult(
            video_path=Path("game.mp4"),
            model_name="mock",
            total_frames=10,
            fps=25.0,
            duration_seconds=0.4,
            processing_time_seconds=0.0,
            frame_results=[],
        )

        assert result.processing_fps == 0.0

    def test_average_inference_time_with_no_frames_is_zero(self) -> None:
        result = VideoDetectionResult(
            video_path=Path("game.mp4"),
            model_name="mock",
            total_frames=0,
            fps=25.0,
            duration_seconds=0.0,
            processing_time_seconds=0.0,
            frame_results=[],
        )

        assert result.average_inference_time_ms == 0.0


class TestDetectionSummary:
    """Tests for DetectionSummary."""

    def test_accepts_valid_summary(self) -> None:
        summary = DetectionSummary(
            total_frames=10,
            total_detections=25,
            detections_per_class={"player": 20, "ball": 5},
            average_detections_per_frame=2.5,
            average_confidence=0.8,
            average_inference_time_ms=15.0,
            max_detections_in_single_frame=6,
        )

        assert summary.total_detections == 25
        assert summary.detections_per_class["player"] == 20


class TestDetectionJob:
    """Tests for DetectionJob."""

    def test_defaults_to_pending_status(self) -> None:
        job = DetectionJob(source_filename="match.mp4")

        assert job.status == JobStatus.PENDING
        assert job.result is None
        assert job.error_message is None

    def test_negative_progress_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            DetectionJob(source_filename="match.mp4", progress_frames_processed=-1)


class TestJobRegistry:
    """Tests for src.services.job_registry.JobRegistry."""

    def test_create_job_starts_pending(self) -> None:
        registry = JobRegistry()

        job = registry.create_job(source_filename="match.mp4")

        assert job.status == JobStatus.PENDING
        assert registry.get_job(job.job_id).job_id == job.job_id

    def test_mark_processing_updates_status(self) -> None:
        registry = JobRegistry()
        job = registry.create_job(source_filename="match.mp4")

        registry.mark_processing(job.job_id)

        assert registry.get_job(job.job_id).status == JobStatus.PROCESSING

    def test_update_progress_sets_frame_counts(self) -> None:
        registry = JobRegistry()
        job = registry.create_job(source_filename="match.mp4")

        registry.update_progress(job.job_id, frames_processed=10, total_frames=100)

        updated = registry.get_job(job.job_id)
        assert updated.progress_frames_processed == 10
        assert updated.progress_total_frames == 100

    def test_mark_completed_attaches_result_and_status(self, sample_detections) -> None:
        registry = JobRegistry()
        job = registry.create_job(source_filename="match.mp4")
        result = VideoDetectionResult(
            video_path=Path("match.mp4"),
            model_name="mock",
            total_frames=1,
            fps=25.0,
            duration_seconds=0.04,
            processing_time_seconds=0.5,
            frame_results=[_frame_result(0, sample_detections)],
        )

        registry.mark_completed(job.job_id, result)

        updated = registry.get_job(job.job_id)
        assert updated.status == JobStatus.COMPLETED
        assert updated.result is not None
        assert updated.result.total_detections == len(sample_detections)

    def test_mark_failed_records_error_message(self) -> None:
        registry = JobRegistry()
        job = registry.create_job(source_filename="match.mp4")

        registry.mark_failed(job.job_id, "boom")

        updated = registry.get_job(job.job_id)
        assert updated.status == JobStatus.FAILED
        assert updated.error_message == "boom"

    def test_get_unknown_job_raises_validation_error(self) -> None:
        registry = JobRegistry()

        with pytest.raises(ValidationError):
            registry.get_job(uuid4())
