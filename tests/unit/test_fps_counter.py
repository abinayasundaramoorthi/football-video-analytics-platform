"""Unit tests for src.utils.fps_counter."""

from __future__ import annotations

import pytest

from src.utils.fps_counter import FPSCounter

pytestmark = pytest.mark.unit


class TestFPSCounter:
    """Tests for src.utils.fps_counter.FPSCounter."""

    def test_fps_is_zero_before_two_ticks(self) -> None:
        counter = FPSCounter()

        assert counter.fps == 0.0
        counter.tick()
        assert counter.fps == 0.0

    def test_fps_is_positive_after_multiple_ticks(self) -> None:
        counter = FPSCounter(window_size=10)

        for _ in range(5):
            counter.tick()

        assert counter.fps > 0.0

    def test_window_size_bounds_history(self) -> None:
        counter = FPSCounter(window_size=3)

        for _ in range(10):
            counter.tick()

        assert len(counter._timestamps) == 3

    def test_reset_clears_history(self) -> None:
        counter = FPSCounter()
        counter.tick()
        counter.tick()

        counter.reset()

        assert counter.fps == 0.0
        assert len(counter._timestamps) == 0
