"""Unit tests for src.services.detection_statistics."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.schemas.detection_result import FrameDetectionResult, VideoDetectionResult
from src.services.detection_statistics import DetectionStatistics

pytestmark = pytest.mark.unit


def _frame_result(frame_number: int, detections, inference_time_ms: float = 10.0):
    return FrameDetectionResult(
        frame_number=frame_number,
        timestamp_seconds=frame_number / 25.0,
        fps=25.0,
        image_width=1920,
        image_height=1080,
        model_name="mock",
        inference_time_ms=inference_time_ms,
        detections=detections,
    )


class TestSummarize:
    """Tests for DetectionStatistics.summarize."""

    def test_empty_input_yields_zeroed_summary(self) -> None:
        stats = DetectionStatistics()

        summary = stats.summarize([])

        assert summary.total_frames == 0
        assert summary.total_detections == 0
        assert summary.detections_per_class == {}
        assert summary.average_detections_per_frame == 0.0
        assert summary.average_confidence == 0.0
        assert summary.max_detections_in_single_frame == 0

    def test_aggregates_counts_and_confidence(self, sample_detections) -> None:
        stats = DetectionStatistics()
        frame_results = [
            _frame_result(0, sample_detections, inference_time_ms=10.0),
            _frame_result(1, sample_detections[:1], inference_time_ms=20.0),
        ]

        summary = stats.summarize(frame_results)

        assert summary.total_frames == 2
        assert summary.total_detections == len(sample_detections) + 1
        assert summary.max_detections_in_single_frame == len(sample_detections)
        assert summary.average_inference_time_ms == pytest.approx(15.0)
        assert summary.detections_per_class["player"] == 2
        assert summary.detections_per_class["ball"] == 1

    def test_average_confidence_matches_manual_calculation(self, sample_detections) -> None:
        stats = DetectionStatistics()
        frame_results = [_frame_result(0, sample_detections)]

        summary = stats.summarize(frame_results)

        expected_average = sum(d.confidence for d in sample_detections) / len(sample_detections)
        assert summary.average_confidence == pytest.approx(expected_average)


class TestSummarizeVideo:
    """Tests for DetectionStatistics.summarize_video."""

    def test_delegates_to_summarize(self, sample_detections) -> None:
        stats = DetectionStatistics()
        video_result = VideoDetectionResult(
            video_path=Path("match.mp4"),
            model_name="mock",
            total_frames=1,
            fps=25.0,
            duration_seconds=0.04,
            processing_time_seconds=1.0,
            frame_results=[_frame_result(0, sample_detections)],
        )

        summary = stats.summarize_video(video_result)

        assert summary.total_frames == 1
        assert summary.total_detections == len(sample_detections)
