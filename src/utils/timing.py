"""Timing utilities for profiling and performance logging.

These helpers are deliberately dependency-light (stdlib ``time`` only) so
they can be used anywhere in the codebase, including hot paths such as
per-frame detection/tracking loops implemented in later phases.
"""

from __future__ import annotations

import functools
import time
from contextlib import ContextDecorator
from typing import Any, Callable, TypeVar

from src.utils.logger import get_logger

logger = get_logger(__name__)

FuncT = TypeVar("FuncT", bound=Callable[..., Any])


class Timer(ContextDecorator):
    """Context manager / decorator that measures elapsed wall-clock time.

    Example:
        >>> with Timer("frame_processing") as timer:
        ...     process_frame(frame)
        >>> print(timer.elapsed_seconds)
    """

    def __init__(self, label: str = "operation", log_result: bool = True) -> None:
        """Initialize the timer.

        Args:
            label: Human-readable label used in log messages.
            log_result: Whether to log the elapsed time on exit.
        """
        self.label = label
        self.log_result = log_result
        self.start_time: float = 0.0
        self.elapsed_seconds: float = 0.0

    def __enter__(self) -> "Timer":
        self.start_time = time.perf_counter()
        return self

    def __exit__(self, *exc_info: Any) -> bool:
        self.elapsed_seconds = time.perf_counter() - self.start_time
        if self.log_result:
            logger.debug(
                "Timer '{label}' finished in {elapsed:.4f}s",
                label=self.label,
                elapsed=self.elapsed_seconds,
            )
        return False


def timed(label: str | None = None) -> Callable[[FuncT], FuncT]:
    """Decorator that logs the execution time of the wrapped function.

    Args:
        label: Optional label; defaults to the function's qualified name.

    Returns:
        The decorated function.
    """

    def decorator(func: FuncT) -> FuncT:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            timer_label = label or func.__qualname__
            with Timer(timer_label):
                return func(*args, **kwargs)

        return wrapper  # type: ignore[return-value]

    return decorator


__all__ = ["Timer", "timed"]
