"""Detection frame annotation engine.

Composes the low-level primitives in :mod:`src.utils.drawing` into a full
frame annotation driven entirely by :class:`~src.config.settings.DrawingSettings`
(colors, thickness, HUD toggle, ...). This is deliberately a standalone
class rather than an implementation of
:class:`~src.core.interfaces.visualizer.Visualizer`, since that interface
operates on a fully tracked :class:`~src.schemas.frame.Frame` (with player
identities); this annotator works one phase earlier, directly on raw
:class:`~src.schemas.detection.Detection` lists.
"""

from __future__ import annotations

from typing import List

import numpy as np

from src.config.settings import DrawingSettings
from src.schemas.detection import Detection
from src.utils.drawing import (
    DEFAULT_BOX_COLOR,
    draw_ball_highlight,
    draw_bounding_box,
    draw_hud,
    draw_label,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)


class DetectionAnnotator:
    """Draws detection overlays (boxes, labels, HUD) onto frame images.

    Args:
        drawing_settings: The active ``drawing`` configuration section.
    """

    def __init__(self, drawing_settings: DrawingSettings) -> None:
        self._settings = drawing_settings
        self._color_lookup = {
            class_name.lower(): tuple(int(channel) for channel in color)
            for class_name, color in drawing_settings.colors.items()
        }

    def _color_for(self, class_name: str) -> tuple[int, int, int]:
        """Look up the configured BGR color for ``class_name``."""
        color = self._color_lookup.get(class_name.lower(), DEFAULT_BOX_COLOR)
        return color  # type: ignore[return-value]

    def annotate_frame(
        self,
        image: np.ndarray,
        detections: List[Detection],
        *,
        frame_number: int | None = None,
        fps: float | None = None,
        in_place: bool = False,
    ) -> np.ndarray:
        """Render detection overlays onto a copy of ``image``.

        Args:
            image: Source BGR frame image.
            detections: Detections to overlay.
            frame_number: If provided (together with ``show_hud``), rendered
                in the HUD block.
            fps: If provided (together with ``show_hud``), rendered in the
                HUD block.
            in_place: If ``True``, draw directly on ``image`` instead of a
                copy. Defaults to ``False`` to avoid surprising the caller
                by mutating their source frame.

        Returns:
            The annotated image (a new array unless ``in_place=True``).
        """
        annotated = image if in_place else image.copy()

        for detection in detections:
            box = detection.bounding_box
            color = self._color_for(detection.class_name)
            x1, y1, x2, y2 = int(box.x1), int(box.y1), int(box.x2), int(box.y2)

            draw_bounding_box(
                annotated, x1, y1, x2, y2, color, thickness=self._settings.box_thickness
            )

            label = detection.class_name
            if self._settings.show_confidence:
                label = f"{label} {detection.confidence:.2f}"
            draw_label(
                annotated,
                label,
                x1,
                y1,
                color,
                font_scale=self._settings.font_scale,
                font_thickness=self._settings.font_thickness,
            )

            if detection.class_name == "ball":
                center_x, center_y = int((x1 + x2) / 2), int((y1 + y2) / 2)
                draw_ball_highlight(
                    annotated,
                    center_x,
                    center_y,
                    self._settings.ball_highlight_radius,
                    color,
                )

        if self._settings.show_hud:
            hud_lines = [f"Detections: {len(detections)}"]
            if frame_number is not None:
                hud_lines.insert(0, f"Frame: {frame_number}")
            if fps is not None:
                hud_lines.append(f"FPS: {fps:.1f}")
            draw_hud(annotated, hud_lines)

        return annotated


__all__ = ["DetectionAnnotator"]
