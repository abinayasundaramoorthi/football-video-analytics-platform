"""FastAPI dependency-injection providers.

Centralizing dependencies here (rather than instantiating settings/loggers
inline in each router) keeps route handlers thin and makes it trivial to
override dependencies in tests via ``app.dependency_overrides``.
"""

from __future__ import annotations

from functools import lru_cache

from src.config import Settings, get_settings
from src.utils.logger import get_logger


@lru_cache(maxsize=1)
def get_api_settings() -> Settings:
    """FastAPI dependency that provides the cached application settings.

    Returns:
        The validated, environment-aware :class:`~src.config.settings.Settings`.
    """
    return get_settings()


def get_api_logger():
    """FastAPI dependency that provides a Loguru logger bound to the API layer.

    Returns:
        A Loguru logger instance bound with ``module="api"``.
    """
    return get_logger("src.api")


__all__ = ["get_api_settings", "get_api_logger"]
