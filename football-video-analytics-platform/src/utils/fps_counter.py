"""FPS measurement utility for the detection pipeline.

Used by the video detection service to report *processing* throughput
(frames processed per second by this pipeline, which is generally lower
than the source video's native FPS), as distinct from the source video's
own encoded FPS reported by :func:`src.utils.video.extract_video_metadata`.
"""

from __future__ import annotations

import time
from collections import deque


class FPSCounter:
    """Rolling-window frames-per-second counter.

    Example:
        >>> counter = FPSCounter(window_size=30)
        >>> for _ in range(100):
        ...     counter.tick()
        >>> counter.fps > 0
        True
    """

    def __init__(self, window_size: int = 30) -> None:
        """Initialize the counter.

        Args:
            window_size: Number of most recent frame timestamps to average
                over. Larger windows produce smoother, less reactive
                readings.
        """
        self.window_size = window_size
        self._timestamps: deque[float] = deque(maxlen=window_size)

    def tick(self) -> None:
        """Record that one frame has just been processed."""
        self._timestamps.append(time.perf_counter())

    @property
    def fps(self) -> float:
        """Current rolling-average frames-per-second.

        Returns:
            The measured FPS, or ``0.0`` if fewer than two ticks have been
            recorded yet.
        """
        if len(self._timestamps) < 2:
            return 0.0
        elapsed = self._timestamps[-1] - self._timestamps[0]
        if elapsed <= 0:
            return 0.0
        return (len(self._timestamps) - 1) / elapsed

    def reset(self) -> None:
        """Clear all recorded timestamps."""
        self._timestamps.clear()


__all__ = ["FPSCounter"]
