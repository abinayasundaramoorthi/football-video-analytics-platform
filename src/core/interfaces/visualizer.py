"""Abstract interface (port) for rendering visual overlays and charts.

A concrete implementation (OpenCV frame annotation, mplsoccer pitch plots,
Plotly interactive charts) will be provided under ``src/visualization`` in a
later phase.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from src.schemas.frame import Frame


class Visualizer(ABC):
    """Contract for rendering a processed frame with visual overlays."""

    @abstractmethod
    def render_frame(self, frame_image: np.ndarray, frame: Frame) -> np.ndarray:
        """Render detection/tracking/formation overlays onto a raw frame image.

        Args:
            frame_image: The raw BGR frame image, shape ``(H, W, 3)``.
            frame: The processed :class:`~src.schemas.frame.Frame` data to
                overlay (bounding boxes, track IDs, ball, etc.).

        Returns:
            A new BGR image with overlays drawn.

        Raises:
            VisualizationError: If rendering fails.
        """
        raise NotImplementedError


__all__ = ["Visualizer"]
