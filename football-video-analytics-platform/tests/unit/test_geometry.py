"""Unit tests for src.utils.geometry."""

from __future__ import annotations

import numpy as np
import pytest

from src.exceptions import ValidationError
from src.utils.geometry import (
    letterbox,
    undo_letterbox_coords,
    xywh_to_xyxy,
    xyxy_to_xywh,
)

pytestmark = pytest.mark.unit


class TestLetterbox:
    """Tests for src.utils.geometry.letterbox."""

    def test_output_is_square_target_size(self) -> None:
        image = np.zeros((360, 640, 3), dtype=np.uint8)

        canvas, transform = letterbox(image, target_size=640)

        assert canvas.shape[:2] == (640, 640)
        assert transform.original_width == 640
        assert transform.original_height == 360

    def test_square_image_needs_no_padding(self) -> None:
        image = np.zeros((300, 300, 3), dtype=np.uint8)

        _, transform = letterbox(image, target_size=300)

        assert transform.pad_x == pytest.approx(0.0, abs=1.0)
        assert transform.pad_y == pytest.approx(0.0, abs=1.0)
        assert transform.scale == pytest.approx(1.0)

    def test_rejects_non_positive_target_size(self) -> None:
        image = np.zeros((100, 100, 3), dtype=np.uint8)

        with pytest.raises(ValidationError):
            letterbox(image, target_size=0)


class TestUndoLetterboxCoords:
    """Tests for src.utils.geometry.undo_letterbox_coords."""

    def test_round_trip_recovers_original_box(self) -> None:
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        _, transform = letterbox(image, target_size=640)

        # A box drawn directly on the (unpadded, unscaled) original image.
        original_box = (100.0, 50.0, 300.0, 250.0)

        # Map it forward into letterboxed-space using the same transform.
        letterboxed_box = (
            original_box[0] * transform.scale + transform.pad_x,
            original_box[1] * transform.scale + transform.pad_y,
            original_box[2] * transform.scale + transform.pad_x,
            original_box[3] * transform.scale + transform.pad_y,
        )

        recovered = undo_letterbox_coords(*letterboxed_box, transform)

        for expected, actual in zip(original_box, recovered):
            assert actual == pytest.approx(expected, abs=1.0)

    def test_clamps_to_original_bounds(self) -> None:
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        _, transform = letterbox(image, target_size=100)

        recovered = undo_letterbox_coords(-50.0, -50.0, 500.0, 500.0, transform)

        assert recovered[0] >= 0.0
        assert recovered[1] >= 0.0
        assert recovered[2] <= transform.original_width
        assert recovered[3] <= transform.original_height


class TestCoordinateConversion:
    """Tests for xyxy <-> xywh conversion helpers."""

    def test_xyxy_to_xywh(self) -> None:
        center_x, center_y, width, height = xyxy_to_xywh(0.0, 0.0, 10.0, 20.0)

        assert (center_x, center_y, width, height) == (5.0, 10.0, 10.0, 20.0)

    def test_xywh_to_xyxy(self) -> None:
        x1, y1, x2, y2 = xywh_to_xyxy(5.0, 10.0, 10.0, 20.0)

        assert (x1, y1, x2, y2) == (0.0, 0.0, 10.0, 20.0)

    def test_round_trip(self) -> None:
        original = (12.5, 34.5, 100.0, 80.0)

        converted = xyxy_to_xywh(*original)
        restored = xywh_to_xyxy(*converted)

        for expected, actual in zip(original, restored):
            assert actual == pytest.approx(expected)
