"""FastAPI dependency-injection providers.

Centralizing dependencies here (rather than instantiating settings/loggers
inline in each router) keeps route handlers thin and makes it trivial to
override dependencies in tests via ``app.dependency_overrides``.
"""

from __future__ import annotations

from functools import lru_cache

from src.config import Settings, get_settings
from src.services import DetectionServices, JobRegistry, get_detection_services, get_job_registry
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


def get_api_detection_services() -> DetectionServices:
    """FastAPI dependency that provides the wired Phase 2 detection services.

    The underlying bundle (and the YOLO model it holds) is cached
    process-wide by :func:`src.services.detection_factory.get_detection_services`,
    so this dependency is cheap to resolve on every request after the first.

    Returns:
        The shared :class:`~src.services.detection_factory.DetectionServices` bundle.
    """
    return get_detection_services()


def get_api_job_registry() -> JobRegistry:
    """FastAPI dependency that provides the shared in-memory job registry.

    Returns:
        The process-wide singleton :class:`~src.services.job_registry.JobRegistry`.
    """
    return get_job_registry()


__all__ = [
    "get_api_settings",
    "get_api_logger",
    "get_api_detection_services",
    "get_api_job_registry",
]
