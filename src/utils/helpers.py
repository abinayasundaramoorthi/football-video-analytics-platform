"""Small, generic, dependency-free helper functions.

Anything here should be a pure function: no I/O, no logging side effects
beyond what the caller expects, easily unit-testable in isolation.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, TypeVar

from src.utils.constants import FILENAME_TIMESTAMP_FORMAT

T = TypeVar("T")


def chunk(items: List[T], size: int) -> Iterable[List[T]]:
    """Yield successive ``size``-sized chunks from ``items``.

    Args:
        items: The list to split.
        size: Maximum size of each chunk (must be positive).

    Yields:
        Successive slices of ``items`` of length ``size`` (the last chunk
        may be shorter).
    """
    if size <= 0:
        raise ValueError("size must be a positive integer")

    for start in range(0, len(items), size):
        yield items[start : start + size]


def flatten(nested: Iterable[Iterable[T]]) -> List[T]:
    """Flatten one level of nesting.

    Args:
        nested: An iterable of iterables.

    Returns:
        A single flat list containing all elements.
    """
    return [item for sublist in nested for item in sublist]


def timestamp_slug() -> str:
    """Return a filesystem-safe UTC timestamp string for filenames.

    Returns:
        A string such as ``20260724_153000``, suitable for building unique
        output filenames (reports, exported clips, etc.).
    """
    return datetime.now(timezone.utc).strftime(FILENAME_TIMESTAMP_FORMAT)


def clamp(value: float, minimum: float, maximum: float) -> float:
    """Clamp ``value`` into the inclusive range ``[minimum, maximum]``.

    Args:
        value: The value to clamp.
        minimum: Lower bound.
        maximum: Upper bound.

    Returns:
        The clamped value.
    """
    return max(minimum, min(value, maximum))


def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """Divide two numbers, returning ``default`` instead of raising on zero division.

    Args:
        numerator: Dividend.
        denominator: Divisor.
        default: Value returned when ``denominator`` is zero.

    Returns:
        ``numerator / denominator``, or ``default`` if ``denominator == 0``.
    """
    return numerator / denominator if denominator != 0 else default


def merge_dicts(*dictionaries: Dict[str, Any]) -> Dict[str, Any]:
    """Shallow-merge multiple dictionaries, later ones taking precedence.

    Args:
        *dictionaries: Dictionaries to merge, in increasing precedence order.

    Returns:
        A new merged dictionary.
    """
    result: Dict[str, Any] = {}
    for dictionary in dictionaries:
        result.update(dictionary)
    return result


__all__ = ["chunk", "flatten", "timestamp_slug", "clamp", "safe_divide", "merge_dicts"]
