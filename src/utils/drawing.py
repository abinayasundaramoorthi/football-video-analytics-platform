"""Low-level OpenCV drawing primitives for frame annotation.

These are pure rendering helpers with no knowledge of the detection
pipeline's orchestration; :mod:`src.detection.annotator` composes them into
a full frame annotation. Keeping them separate makes each primitive
independently unit-testable and reusable by the future tracking/formation
visualizers.
"""

from __future__ import annotations

import cv2
import numpy as np

#: Default BGR color used when a class has no configured color.
DEFAULT_BOX_COLOR: tuple[int, int, int] = (200, 200, 200)


def draw_bounding_box(
    image: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: tuple[int, int, int],
    thickness: int = 2,
) -> np.ndarray:
    """Draw a rectangle bounding box on ``image`` in place.

    Args:
        image: BGR image to draw on (mutated in place).
        x1: Left edge, in pixels.
        y1: Top edge, in pixels.
        x2: Right edge, in pixels.
        y2: Bottom edge, in pixels.
        color: BGR color tuple.
        thickness: Line thickness, in pixels.

    Returns:
        The same ``image`` array, for convenient chaining.
    """
    cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)
    return image


def draw_label(
    image: np.ndarray,
    text: str,
    x: int,
    y: int,
    color: tuple[int, int, int],
    font_scale: float = 0.5,
    font_thickness: int = 1,
) -> np.ndarray:
    """Draw a text label with a filled background box above ``(x, y)``.

    Args:
        image: BGR image to draw on (mutated in place).
        text: Label text (e.g. ``"player 0.87"``).
        x: Left x-coordinate for the label's background box.
        y: Top y-coordinate that the label sits above (typically the box's
            ``y1``).
        color: BGR background color for the label.
        font_scale: OpenCV font scale.
        font_thickness: OpenCV font thickness.

    Returns:
        The same ``image`` array, for convenient chaining.
    """
    font = cv2.FONT_HERSHEY_SIMPLEX
    (text_width, text_height), baseline = cv2.getTextSize(
        text, font, font_scale, font_thickness
    )
    label_top = max(0, y - text_height - baseline - 4)

    cv2.rectangle(
        image,
        (x, label_top),
        (x + text_width + 4, label_top + text_height + baseline + 4),
        color,
        thickness=-1,
    )
    text_color = _contrasting_text_color(color)
    cv2.putText(
        image,
        text,
        (x + 2, label_top + text_height + 2),
        font,
        font_scale,
        text_color,
        font_thickness,
        lineType=cv2.LINE_AA,
    )
    return image


def draw_ball_highlight(
    image: np.ndarray,
    center_x: int,
    center_y: int,
    radius: int,
    color: tuple[int, int, int],
) -> np.ndarray:
    """Draw a highlight ring around the ball's position for visibility.

    Args:
        image: BGR image to draw on (mutated in place).
        center_x: Ball center x-coordinate, in pixels.
        center_y: Ball center y-coordinate, in pixels.
        radius: Ring radius, in pixels.
        color: BGR color tuple.

    Returns:
        The same ``image`` array, for convenient chaining.
    """
    cv2.circle(image, (center_x, center_y), radius, color, thickness=2, lineType=cv2.LINE_AA)
    return image


def draw_hud(
    image: np.ndarray,
    lines: list[str],
    origin: tuple[int, int] = (10, 25),
    line_height: int = 22,
    font_scale: float = 0.6,
    color: tuple[int, int, int] = (255, 255, 255),
    background: tuple[int, int, int] = (0, 0, 0),
) -> np.ndarray:
    """Draw a heads-up-display text block (frame counter, FPS, detection count).

    Args:
        image: BGR image to draw on (mutated in place).
        lines: Lines of text to render, top to bottom.
        origin: ``(x, y)`` pixel coordinate of the first line's baseline.
        line_height: Vertical spacing between lines, in pixels.
        font_scale: OpenCV font scale.
        color: BGR text color.
        background: BGR color of the semi-opaque backing rectangle.

    Returns:
        The same ``image`` array, for convenient chaining.
    """
    font = cv2.FONT_HERSHEY_SIMPLEX
    x, y = origin

    max_width = max(
        (cv2.getTextSize(line, font, font_scale, 1)[0][0] for line in lines), default=0
    )
    overlay = image.copy()
    cv2.rectangle(
        overlay,
        (x - 8, y - 20),
        (x + max_width + 10, y + line_height * len(lines) - 4),
        background,
        thickness=-1,
    )
    cv2.addWeighted(overlay, 0.45, image, 0.55, 0, dst=image)

    for index, line in enumerate(lines):
        cv2.putText(
            image,
            line,
            (x, y + index * line_height),
            font,
            font_scale,
            color,
            1,
            lineType=cv2.LINE_AA,
        )
    return image


def _contrasting_text_color(background: tuple[int, int, int]) -> tuple[int, int, int]:
    """Return black or white text color for readable contrast against ``background``.

    Args:
        background: BGR background color.

    Returns:
        ``(0, 0, 0)`` or ``(255, 255, 255)``, whichever contrasts better.
    """
    b, g, r = background
    luminance = 0.114 * b + 0.587 * g + 0.299 * r
    return (0, 0, 0) if luminance > 140 else (255, 255, 255)


__all__ = [
    "DEFAULT_BOX_COLOR",
    "draw_bounding_box",
    "draw_label",
    "draw_ball_highlight",
    "draw_hud",
]
