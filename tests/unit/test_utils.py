"""Unit tests for src.utils helper modules."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.exceptions import ValidationError
from src.utils.filesystem import ensure_directory, file_size_mb, list_files, safe_filename
from src.utils.helpers import chunk, clamp, flatten, safe_divide
from src.utils.validators import validate_confidence, validate_video_extension

pytestmark = pytest.mark.unit


class TestHelpers:
    """Tests for src.utils.helpers."""

    def test_chunk_splits_into_expected_sizes(self) -> None:
        result = list(chunk([1, 2, 3, 4, 5], 2))

        assert result == [[1, 2], [3, 4], [5]]

    def test_chunk_rejects_non_positive_size(self) -> None:
        with pytest.raises(ValueError):
            list(chunk([1, 2, 3], 0))

    def test_flatten_combines_nested_lists(self) -> None:
        assert flatten([[1, 2], [3], []]) == [1, 2, 3]

    def test_clamp_bounds_value(self) -> None:
        assert clamp(15, 0, 10) == 10
        assert clamp(-5, 0, 10) == 0
        assert clamp(5, 0, 10) == 5

    def test_safe_divide_returns_default_on_zero(self) -> None:
        assert safe_divide(10, 0, default=-1) == -1
        assert safe_divide(10, 2) == 5


class TestValidators:
    """Tests for src.utils.validators."""

    def test_validate_confidence_accepts_valid_range(self) -> None:
        assert validate_confidence(0.5) == 0.5

    def test_validate_confidence_rejects_out_of_range(self) -> None:
        with pytest.raises(ValidationError):
            validate_confidence(1.2)

    def test_validate_video_extension_accepts_supported_format(self) -> None:
        path = Path("match.mp4")
        assert validate_video_extension(path, [".mp4", ".avi"]) == path

    def test_validate_video_extension_rejects_unsupported_format(self) -> None:
        with pytest.raises(ValidationError):
            validate_video_extension(Path("match.exe"), [".mp4", ".avi"])


class TestFilesystem:
    """Tests for src.utils.filesystem."""

    def test_ensure_directory_creates_missing_dirs(self, tmp_path: Path) -> None:
        target = tmp_path / "a" / "b" / "c"

        result = ensure_directory(target)

        assert result.is_dir()

    def test_list_files_filters_by_extension(self, tmp_path: Path) -> None:
        (tmp_path / "clip.mp4").write_bytes(b"data")
        (tmp_path / "notes.txt").write_text("hello")

        result = list_files(tmp_path, extensions=[".mp4"])

        assert [p.name for p in result] == ["clip.mp4"]

    def test_list_files_rejects_missing_directory(self, tmp_path: Path) -> None:
        with pytest.raises(ValidationError):
            list_files(tmp_path / "does-not-exist")

    def test_file_size_mb_computes_expected_size(self, tmp_path: Path) -> None:
        file_path = tmp_path / "one_mb.bin"
        file_path.write_bytes(b"0" * (1024 * 1024))

        assert file_size_mb(file_path) == pytest.approx(1.0)

    def test_safe_filename_strips_path_components(self) -> None:
        assert safe_filename("../../etc/passwd") == "passwd"
