"""Unit tests for src.services.prediction_exporter."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.schemas.detection_result import FrameDetectionResult, VideoDetectionResult
from src.services.prediction_exporter import PredictionExporter

pytestmark = pytest.mark.unit


@pytest.fixture()
def video_result(sample_detections) -> VideoDetectionResult:
    """A minimal, valid VideoDetectionResult with two frames of detections."""
    frame_results = [
        FrameDetectionResult(
            frame_number=0,
            timestamp_seconds=0.0,
            fps=25.0,
            image_width=1920,
            image_height=1080,
            model_name="mock-yolov8n",
            inference_time_ms=12.5,
            detections=sample_detections,
        ),
        FrameDetectionResult(
            frame_number=1,
            timestamp_seconds=0.04,
            fps=25.0,
            image_width=1920,
            image_height=1080,
            model_name="mock-yolov8n",
            inference_time_ms=11.0,
            detections=sample_detections[:1],
        ),
    ]
    return VideoDetectionResult(
        video_path=Path("match_highlights.mp4"),
        model_name="mock-yolov8n",
        total_frames=2,
        fps=25.0,
        duration_seconds=0.08,
        processing_time_seconds=1.5,
        frame_results=frame_results,
    )


class TestToJson:
    """Tests for PredictionExporter.to_json."""

    def test_writes_a_json_file_with_expected_contents(
        self, video_result: VideoDetectionResult, tmp_path: Path
    ) -> None:
        exporter = PredictionExporter()

        output_path = exporter.to_json(video_result, tmp_path)

        assert output_path.is_file()
        assert output_path.suffix == ".json"

        payload = json.loads(output_path.read_text(encoding="utf-8"))
        assert payload["model_name"] == "mock-yolov8n"
        assert len(payload["frame_results"]) == 2

    def test_creates_output_directory_if_missing(
        self, video_result: VideoDetectionResult, tmp_path: Path
    ) -> None:
        exporter = PredictionExporter()
        nested_dir = tmp_path / "nested" / "json"

        output_path = exporter.to_json(video_result, nested_dir)

        assert output_path.is_file()
        assert output_path.parent == nested_dir


class TestToCsv:
    """Tests for PredictionExporter.to_csv."""

    def test_writes_one_row_per_detection(
        self, video_result: VideoDetectionResult, tmp_path: Path, sample_detections
    ) -> None:
        exporter = PredictionExporter()

        output_path = exporter.to_csv(video_result, tmp_path)

        assert output_path.is_file()
        assert output_path.suffix == ".csv"

        dataframe = pd.read_csv(output_path)
        expected_rows = len(sample_detections) + 1  # frame 0 (all) + frame 1 (first only)
        assert len(dataframe) == expected_rows
        assert set(dataframe["class_name"]) <= {"player", "goalkeeper", "ball"}

    def test_csv_contains_expected_columns(
        self, video_result: VideoDetectionResult, tmp_path: Path
    ) -> None:
        exporter = PredictionExporter()

        output_path = exporter.to_csv(video_result, tmp_path)

        dataframe = pd.read_csv(output_path)
        for expected_column in ("frame_number", "class_name", "confidence", "x1", "y1", "x2", "y2"):
            assert expected_column in dataframe.columns

    def test_empty_frame_results_produce_empty_csv(self, tmp_path: Path) -> None:
        exporter = PredictionExporter()
        empty_result = VideoDetectionResult(
            video_path=Path("empty.mp4"),
            model_name="mock",
            total_frames=0,
            fps=25.0,
            duration_seconds=0.0,
            processing_time_seconds=0.1,
            frame_results=[],
        )

        output_path = exporter.to_csv(empty_result, tmp_path)

        dataframe = pd.read_csv(output_path)
        assert len(dataframe) == 0
