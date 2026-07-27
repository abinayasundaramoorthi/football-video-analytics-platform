"""Integration tests for the detection API endpoints (POST/GET /detect/*).

These tests exercise the real HTTP layer, real validation, real
image/video I/O, and real JSON/CSV export - the only thing swapped out is
the underlying :class:`~src.core.interfaces.detector.Detector`, replaced
with :class:`~tests.conftest.MockDetector` so no actual YOLO weights need
to be downloaded or loaded.
"""

from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.api.dependencies import get_api_detection_services, get_api_job_registry
from src.config import get_settings
from src.services.detection_factory import build_detection_services
from src.services.job_registry import JobRegistry

pytestmark = pytest.mark.integration


@pytest.fixture()
def client(mock_detector) -> TestClient:
    """A TestClient wired to real services, but with a mocked Detector."""
    settings = get_settings()
    services = build_detection_services(settings=settings, detector=mock_detector)
    registry = JobRegistry()

    app = create_app()
    app.dependency_overrides[get_api_detection_services] = lambda: services
    app.dependency_overrides[get_api_job_registry] = lambda: registry

    return TestClient(app)


def _encode_test_image_bytes() -> bytes:
    """Build a small, valid in-memory JPEG for upload tests."""
    image = np.zeros((120, 160, 3), dtype=np.uint8)
    success, buffer = cv2.imencode(".jpg", image)
    assert success
    return buffer.tobytes()


def _encode_test_video_bytes(tmp_path: Path, frame_count: int = 3) -> bytes:
    """Build a small, valid on-disk MP4 (returned as bytes) for upload tests."""
    video_path = tmp_path / "source_for_upload.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, 10.0, (64, 48))
    for _ in range(frame_count):
        writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
    writer.release()
    return video_path.read_bytes()


class TestModelsEndpoint:
    """Integration tests for GET /api/v1/detect/models."""

    def test_lists_all_variants_and_marks_active_one(self, client: TestClient) -> None:
        settings = get_settings()

        response = client.get(f"{settings.api.prefix}/detect/models")

        assert response.status_code == 200
        payload = response.json()
        assert payload["active_variant"] == settings.detection.model_variant
        variants = {entry["variant"] for entry in payload["available_variants"]}
        assert {"yolov8n", "yolov8s", "yolov8m", "yolov8l", "yolov8x"} <= variants
        active_flags = [e["is_active"] for e in payload["available_variants"]]
        assert active_flags.count(True) == 1


class TestClassesEndpoint:
    """Integration tests for GET /api/v1/detect/classes."""

    def test_lists_configured_and_canonical_classes(self, client: TestClient) -> None:
        settings = get_settings()

        response = client.get(f"{settings.api.prefix}/detect/classes")

        assert response.status_code == 200
        payload = response.json()
        assert payload["configured_classes"] == list(settings.detection.classes)
        assert "unknown" in payload["canonical_classes"]
        assert "ball" in payload["canonical_classes"]


class TestImageDetectionEndpoint:
    """Integration tests for POST /api/v1/detect/image."""

    def test_detects_objects_in_uploaded_image(
        self, client: TestClient, sample_detections
    ) -> None:
        settings = get_settings()
        image_bytes = _encode_test_image_bytes()

        response = client.post(
            f"{settings.api.prefix}/detect/image",
            files={"file": ("frame.jpg", io.BytesIO(image_bytes), "image/jpeg")},
        )

        assert response.status_code == 200
        payload = response.json()
        assert payload["result"]["detection_count"] == len(sample_detections)
        assert payload["summary"]["total_detections"] == len(sample_detections)


class TestVideoDetectionEndpoint:
    """Integration tests for POST /api/v1/detect/video and GET /detect/status/{job_id}."""

    def test_submits_job_and_completes_via_background_task(
        self, client: TestClient, tmp_path: Path, sample_detections
    ) -> None:
        settings = get_settings()
        video_bytes = _encode_test_video_bytes(tmp_path)

        submit_response = client.post(
            f"{settings.api.prefix}/detect/video",
            files={"file": ("clip.mp4", io.BytesIO(video_bytes), "video/mp4")},
        )

        assert submit_response.status_code == 202
        job_id = submit_response.json()["job_id"]

        status_response = client.get(f"{settings.api.prefix}/detect/status/{job_id}")

        assert status_response.status_code == 200
        payload = status_response.json()
        assert payload["status"] == "completed"
        assert payload["result"]["total_frames"] == 3
        assert payload["result"]["total_detections"] == len(sample_detections) * 3

    def test_status_for_unknown_job_returns_error(self, client: TestClient) -> None:
        settings = get_settings()
        fake_job_id = "00000000-0000-0000-0000-000000000000"

        response = client.get(f"{settings.api.prefix}/detect/status/{fake_job_id}")

        assert response.status_code == 422
