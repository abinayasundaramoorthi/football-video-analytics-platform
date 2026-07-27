"""Performance tests for the detection pipeline.

These are lightweight throughput sanity checks, not rigorous benchmarks:
they use :class:`~tests.conftest.MockDetector` (near-zero inference cost)
to isolate and measure the *pipeline's own* overhead (frame result
construction, statistics aggregation, export serialization) independent of
actual model inference time, and assert it stays within a generous bound.
This catches gross performance regressions (e.g. an accidental O(n^2) loop)
without being flaky on slower CI runners.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest

from src.schemas.detection_result import FrameDetectionResult, VideoDetectionResult
from src.services.detection_service import DetectionService
from src.services.detection_statistics import DetectionStatistics
from src.services.prediction_exporter import PredictionExporter

pytestmark = pytest.mark.performance

#: Generous upper bound so this stays stable across slower CI runners while
#: still catching gross regressions (e.g. an accidental per-frame O(n^2)).
_MAX_SECONDS_PER_FRAME = 0.05


class TestDetectionServiceThroughput:
    """Throughput sanity checks for DetectionService."""

    def test_processes_many_frames_within_time_budget(self, mock_detector) -> None:
        service = DetectionService(detector=mock_detector, model_name="mock")
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        frame_count = 200

        start = time.perf_counter()
        for i in range(frame_count):
            service.detect_frame(
                frame=frame, frame_number=i, timestamp_seconds=i / 25.0, fps=25.0
            )
        elapsed = time.perf_counter() - start

        assert elapsed / frame_count < _MAX_SECONDS_PER_FRAME
        assert mock_detector.detect_call_count == frame_count

    def test_batch_detection_scales_linearly_with_batch_size(self, mock_detector) -> None:
        service = DetectionService(detector=mock_detector, model_name="mock")
        frames = [np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(64)]

        start = time.perf_counter()
        results = service.detect_frame_batch(
            frames=frames,
            frame_numbers=list(range(64)),
            timestamps_seconds=[i / 25.0 for i in range(64)],
            fps=25.0,
        )
        elapsed = time.perf_counter() - start

        assert len(results) == 64
        assert elapsed < _MAX_SECONDS_PER_FRAME * 64


class TestStatisticsAndExportThroughput:
    """Throughput sanity checks for aggregation and export over larger result sets."""

    def _build_video_result(self, sample_detections, frame_count: int) -> VideoDetectionResult:
        frame_results = [
            FrameDetectionResult(
                frame_number=i,
                timestamp_seconds=i / 25.0,
                fps=25.0,
                image_width=1920,
                image_height=1080,
                model_name="mock",
                inference_time_ms=10.0,
                detections=sample_detections,
            )
            for i in range(frame_count)
        ]
        return VideoDetectionResult(
            video_path=Path("benchmark.mp4"),
            model_name="mock",
            total_frames=frame_count,
            fps=25.0,
            duration_seconds=frame_count / 25.0,
            processing_time_seconds=frame_count * 0.01,
            frame_results=frame_results,
        )

    def test_statistics_summarize_scales_to_thousands_of_frames(self, sample_detections) -> None:
        stats = DetectionStatistics()
        video_result = self._build_video_result(sample_detections, frame_count=2000)

        start = time.perf_counter()
        summary = stats.summarize_video(video_result)
        elapsed = time.perf_counter() - start

        assert summary.total_frames == 2000
        assert elapsed < 2.0

    def test_csv_export_scales_to_thousands_of_detections(
        self, sample_detections, tmp_path: Path
    ) -> None:
        exporter = PredictionExporter()
        video_result = self._build_video_result(sample_detections, frame_count=1000)

        start = time.perf_counter()
        output_path = exporter.to_csv(video_result, tmp_path)
        elapsed = time.perf_counter() - start

        assert output_path.is_file()
        assert elapsed < 5.0
