"""Abstract interface (port) for the match analytics engine.

A concrete implementation (possession, speed, distance, heatmaps, ...) will
be provided under ``src/analytics`` in a later phase.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List

from src.schemas.analytics import MatchAnalytics
from src.schemas.frame import Frame


class AnalyticsEngine(ABC):
    """Contract for computing aggregate match analytics from tracked frames."""

    @abstractmethod
    def compute(self, frames: List[Frame]) -> MatchAnalytics:
        """Compute aggregate analytics from a sequence of processed frames.

        Args:
            frames: Chronologically ordered, fully processed frames
                (detections + tracking + pitch-space positions applied).

        Returns:
            The computed :class:`~src.schemas.analytics.MatchAnalytics`.

        Raises:
            AnalyticsError: If analytics computation fails.
        """
        raise NotImplementedError


__all__ = ["AnalyticsEngine"]
