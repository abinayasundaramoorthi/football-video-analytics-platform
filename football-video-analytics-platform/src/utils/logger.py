"""Centralized Loguru configuration for the entire platform.

Every module should obtain a logger via :func:`get_logger` rather than
calling ``loguru.logger`` directly, and rather than instantiating stdlib
``logging.Logger`` objects. This guarantees a single, consistently
configured sink setup (console + rotating file + dedicated error file)
across the FastAPI app, the Streamlit dashboard, and any scripts.

The configuration itself (level, rotation, retention, format, ...) is fully
driven by :class:`src.config.settings.LoggingSettings` - nothing here is
hardcoded.
"""

from __future__ import annotations

import sys
import threading
from pathlib import Path
from typing import Optional

from loguru import logger as _loguru_logger

_configured: bool = False
_configuration_lock = threading.Lock()


def configure_logging(force: bool = False) -> None:
    """Configure Loguru sinks (console + rotating files) from settings.

    This function is idempotent: calling it multiple times will not create
    duplicate sinks unless ``force=True`` is passed, which is primarily
    useful in tests that need to reconfigure logging after mutating
    settings.

    Args:
        force: If ``True``, remove existing sinks and reconfigure even if
            :func:`configure_logging` was already called in this process.
    """
    global _configured

    with _configuration_lock:
        if _configured and not force:
            return

        # Imported lazily to avoid a circular import between
        # src.config.settings <-> src.utils.logger at module load time.
        from src.config import get_settings

        settings = get_settings()
        logging_settings = settings.logging
        logs_dir: Path = settings.paths.resolved("logs_dir")
        logs_dir.mkdir(parents=True, exist_ok=True)

        _loguru_logger.remove()

        if logging_settings.console_enabled:
            _loguru_logger.add(
                sys.stderr,
                level=logging_settings.level,
                format=logging_settings.format,
                backtrace=logging_settings.backtrace,
                diagnose=logging_settings.diagnose,
                serialize=logging_settings.serialize,
                enqueue=True,
            )

        if logging_settings.file_enabled:
            _loguru_logger.add(
                logs_dir / logging_settings.file_name,
                level=logging_settings.level,
                format=logging_settings.format,
                rotation=logging_settings.rotation,
                retention=logging_settings.retention,
                compression=logging_settings.compression,
                backtrace=logging_settings.backtrace,
                diagnose=logging_settings.diagnose,
                serialize=logging_settings.serialize,
                enqueue=True,
            )

            _loguru_logger.add(
                logs_dir / logging_settings.error_file_name,
                level="ERROR",
                format=logging_settings.format,
                rotation=logging_settings.rotation,
                retention=logging_settings.retention,
                compression=logging_settings.compression,
                backtrace=logging_settings.backtrace,
                diagnose=logging_settings.diagnose,
                serialize=logging_settings.serialize,
                enqueue=True,
            )

        _configured = True


def get_logger(name: Optional[str] = None):
    """Return a Loguru logger bound to ``name``, configuring sinks on first use.

    Args:
        name: Typically ``__name__`` of the calling module. Bound as the
            ``module`` context so it appears in the configured log format.

    Returns:
        A Loguru ``Logger`` instance (bound), ready to use.
    """
    configure_logging()
    return _loguru_logger.bind(module=name or "app")


__all__ = ["configure_logging", "get_logger"]
