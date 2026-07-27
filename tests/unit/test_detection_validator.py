"""Unit tests for src.services.detection_validator."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.exceptions import ValidationError
from src.services.detection_validator import DetectionValidator

pytestmark = pytest.mark.unit


def _write_dummy_file(path: Path, size_bytes: int = 2048) -> Path:
    path.write_bytes(b"0" * size_bytes)
    return path


class TestValidateVideo:
    """Tests for DetectionValidator.validate_video."""

    def test_accepts_a_plausible_supported_video(self, settings, tmp_path: Path) -> None:
        validator = DetectionValidator(settings)
        video_path = _write_dummy_file(tmp_path / "clip.mp4")

        assert validator.validate_video(video_path) == video_path

    def test_rejects_missing_file(self, settings, tmp_path: Path) -> None:
        validator = DetectionValidator(settings)

        with pytest.raises(ValidationError):
            validator.validate_video(tmp_path / "does_not_exist.mp4")

    def test_rejects_unsupported_extension(self, settings, tmp_path: Path) -> None:
        validator = DetectionValidator(settings)
        video_path = _write_dummy_file(tmp_path / "clip.txt")

        with pytest.raises(ValidationError):
            validator.validate_video(video_path)

    def test_rejects_implausibly_small_file(self, settings, tmp_path: Path) -> None:
        validator = DetectionValidator(settings)
        video_path = _write_dummy_file(tmp_path / "clip.mp4", size_bytes=0)

        with pytest.raises(ValidationError):
            validator.validate_video(video_path)


class TestValidateImage:
    """Tests for DetectionValidator.validate_image."""

    def test_accepts_a_plausible_supported_image(self, settings, tmp_path: Path) -> None:
        validator = DetectionValidator(settings)
        image_path = _write_dummy_file(tmp_path / "frame.jpg")

        assert validator.validate_image(image_path) == image_path

    def test_rejects_unsupported_extension(self, settings, tmp_path: Path) -> None:
        validator = DetectionValidator(settings)
        image_path = _write_dummy_file(tmp_path / "frame.gif")

        with pytest.raises(ValidationError):
            validator.validate_image(image_path)


class TestValidateImageFolder:
    """Tests for DetectionValidator.validate_image_folder."""

    def test_returns_sorted_supported_images(self, settings, tmp_path: Path) -> None:
        validator = DetectionValidator(settings)
        _write_dummy_file(tmp_path / "b.jpg")
        _write_dummy_file(tmp_path / "a.png")
        _write_dummy_file(tmp_path / "ignored.txt")

        result = validator.validate_image_folder(tmp_path)

        assert [p.name for p in result] == ["a.png", "b.jpg"]

    def test_rejects_missing_folder(self, settings, tmp_path: Path) -> None:
        validator = DetectionValidator(settings)

        with pytest.raises(ValidationError):
            validator.validate_image_folder(tmp_path / "missing")

    def test_rejects_folder_with_no_supported_images(self, settings, tmp_path: Path) -> None:
        validator = DetectionValidator(settings)
        _write_dummy_file(tmp_path / "notes.txt")

        with pytest.raises(ValidationError):
            validator.validate_image_folder(tmp_path)
