"""Unit tests for the pure helper functions in src.detection.yolo_detector.

These tests deliberately avoid loading an actual YOLO model - they only
exercise :func:`resolve_weights_path` and :func:`resolve_device`, which are
plain functions over configuration and the filesystem.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.config.settings import DetectionSettings, PathSettings
from src.detection.yolo_detector import VARIANT_WEIGHTS, resolve_device, resolve_weights_path
from src.exceptions import ModelLoadError

pytestmark = pytest.mark.unit


def _path_settings(tmp_path: Path) -> PathSettings:
    """Build a PathSettings instance rooted entirely under tmp_path."""
    return PathSettings(
        root_dir=tmp_path,
        data_dir=tmp_path / "data",
        raw_data_dir=tmp_path / "data" / "raw",
        processed_data_dir=tmp_path / "data" / "processed",
        sample_data_dir=tmp_path / "data" / "sample",
        models_dir=tmp_path / "models",
        weights_dir=tmp_path / "models" / "weights",
        outputs_dir=tmp_path / "outputs",
        reports_dir=tmp_path / "outputs" / "reports",
        logs_dir=tmp_path / "logs",
        assets_dir=tmp_path / "assets",
        videos_dir=tmp_path / "assets" / "videos",
    )


def _detection_settings(**overrides) -> DetectionSettings:
    defaults = dict(
        model_variant="yolov8n",
        weights_path=None,
        model_name="yolov8n.pt",
        confidence_threshold=0.35,
        iou_threshold=0.45,
        device="auto",
    )
    defaults.update(overrides)
    return DetectionSettings(**defaults)


class TestResolveWeightsPath:
    """Tests for resolve_weights_path."""

    def test_falls_back_to_variant_default_when_not_cached_locally(self, tmp_path: Path) -> None:
        paths = _path_settings(tmp_path)
        detection_settings = _detection_settings(model_variant="yolov8s", weights_path=None)

        resolved = resolve_weights_path(detection_settings, paths)

        assert resolved == VARIANT_WEIGHTS["yolov8s"]

    def test_prefers_locally_cached_variant_weights(self, tmp_path: Path) -> None:
        paths = _path_settings(tmp_path)
        weights_dir = paths.resolved("weights_dir")
        weights_dir.mkdir(parents=True, exist_ok=True)
        cached_file = weights_dir / VARIANT_WEIGHTS["yolov8n"]
        cached_file.write_bytes(b"fake-weights")

        detection_settings = _detection_settings(model_variant="yolov8n", weights_path=None)

        resolved = resolve_weights_path(detection_settings, paths)

        assert resolved == str(cached_file)

    def test_absolute_explicit_weights_path_is_used_verbatim(self, tmp_path: Path) -> None:
        paths = _path_settings(tmp_path)
        custom_weights = tmp_path / "custom" / "football-v1.pt"
        detection_settings = _detection_settings(weights_path=str(custom_weights))

        resolved = resolve_weights_path(detection_settings, paths)

        assert resolved == str(custom_weights)

    def test_relative_explicit_weights_path_found_locally(self, tmp_path: Path) -> None:
        paths = _path_settings(tmp_path)
        weights_dir = paths.resolved("weights_dir")
        weights_dir.mkdir(parents=True, exist_ok=True)
        custom_file = weights_dir / "football-players-v1.pt"
        custom_file.write_bytes(b"fake-weights")

        detection_settings = _detection_settings(weights_path="football-players-v1.pt")

        resolved = resolve_weights_path(detection_settings, paths)

        assert resolved == str(custom_file)

    def test_relative_explicit_weights_path_not_found_passes_through(
        self, tmp_path: Path
    ) -> None:
        paths = _path_settings(tmp_path)
        detection_settings = _detection_settings(weights_path="yolov8n.pt")

        resolved = resolve_weights_path(detection_settings, paths)

        assert resolved == "yolov8n.pt"

    def test_unknown_variant_without_explicit_weights_raises(self, tmp_path: Path) -> None:
        paths = _path_settings(tmp_path)
        detection_settings = _detection_settings(model_variant="yolov99-mega", weights_path=None)

        with pytest.raises(ModelLoadError):
            resolve_weights_path(detection_settings, paths)


class TestResolveDevice:
    """Tests for resolve_device."""

    def test_explicit_cpu_is_passed_through(self) -> None:
        assert resolve_device("cpu") == "cpu"

    def test_explicit_custom_device_is_passed_through(self) -> None:
        assert resolve_device("mps") == "mps"
        assert resolve_device("cuda:1") == "cuda:1"

    def test_auto_resolves_to_a_concrete_device(self) -> None:
        # Without asserting which device (depends on the test machine's
        # hardware/torch install), the result must be a non-empty string
        # and must not be the literal "auto" placeholder.
        resolved = resolve_device("auto")

        assert resolved
        assert resolved != "auto"
