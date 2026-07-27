"""Unit tests for src.services.detection_service."""

from __future__ import annotations

import numpy as np
import pytest

from src.services.detection_service import DetectionService

pytestmark = pytest.mark.unit


class TestDetectFrame:
    """Tests for DetectionService.detect_frame."""

    def test_returns_populated_frame_result(self, mock_detector, sample_detections) -> None:
        service = DetectionService(detector=mock_detector, model_name="mock-yolov8n")
        frame = np.zeros((480, 640, 3), dtype=np.uint8)

        result = service.detect_frame(
            frame=frame, frame_number=7, timestamp_seconds=0.28, fps=25.0
        )

        assert result.frame_number == 7
        assert result.timestamp_seconds == pytest.approx(0.28)
        assert result.fps == pytest.approx(25.0)
        assert result.image_width == 640
        assert result.image_height == 480
        assert result.model_name == "mock-yolov8n"
        assert result.inference_time_ms >= 0.0
        assert result.detections == sample_detections
        assert mock_detector.detect_call_count == 1

    def test_model_name_property_matches_constructor_arg(self, mock_detector) -> None:
        service = DetectionService(detector=mock_detector, model_name="yolov8s")

        assert service.model_name == "yolov8s"

    def test_empty_detector_output_yields_zero_detections(self, mock_detector) -> None:
        mock_detector.detections = []
        service = DetectionService(detector=mock_detector, model_name="mock")
        frame = np.zeros((100, 100, 3), dtype=np.uint8)

        result = service.detect_frame(frame=frame, frame_number=0, timestamp_seconds=0.0, fps=30.0)

        assert result.detection_count == 0


class TestDetectFrameBatch:
    """Tests for DetectionService.detect_frame_batch."""

    def test_returns_one_result_per_frame(self, mock_detector) -> None:
        service = DetectionService(detector=mock_detector, model_name="mock")
        frames = [np.zeros((10, 10, 3), dtype=np.uint8) for _ in range(3)]

        results = service.detect_frame_batch(
            frames=frames,
            frame_numbers=[0, 1, 2],
            timestamps_seconds=[0.0, 0.04, 0.08],
            fps=25.0,
        )

        assert len(results) == 3
        assert [r.frame_number for r in results] == [0, 1, 2]
        assert mock_detector.detect_batch_call_count == 1

    def test_empty_batch_returns_empty_list(self, mock_detector) -> None:
        service = DetectionService(detector=mock_detector, model_name="mock")

        results = service.detect_frame_batch(
            frames=[], frame_numbers=[], timestamps_seconds=[], fps=25.0
        )

        assert results == []
        assert mock_detector.detect_batch_call_count == 0

    def test_mismatched_lengths_raise_value_error(self, mock_detector) -> None:
        service = DetectionService(detector=mock_detector, model_name="mock")
        frames = [np.zeros((10, 10, 3), dtype=np.uint8)]

        with pytest.raises(ValueError):
            service.detect_frame_batch(
                frames=frames, frame_numbers=[0, 1], timestamps_seconds=[0.0], fps=25.0
            )
