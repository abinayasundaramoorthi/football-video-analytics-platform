#!/usr/bin/env python3
"""Entry-point script to run the FastAPI server.

Usage::

    python scripts/run_api.py

All host/port/reload/worker settings come from configuration
(``configs/*.yaml`` + environment variables) - nothing is hardcoded here.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running this script directly (``python scripts/run_api.py``) without
# requiring the package to be installed in editable mode first.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import uvicorn

from src.config import get_settings
from src.utils.logger import get_logger

logger = get_logger(__name__)


def main() -> None:
    """Launch the FastAPI application with uvicorn using active settings."""
    settings = get_settings()

    logger.info(
        "Starting API server | host={host} port={port} reload={reload} workers={workers}",
        host=settings.api.host,
        port=settings.api.port,
        reload=settings.api.reload,
        workers=settings.api.workers,
    )

    uvicorn.run(
        "src.api.app:app",
        host=settings.api.host,
        port=settings.api.port,
        reload=settings.api.reload,
        workers=settings.api.workers if not settings.api.reload else 1,
        log_level=settings.logging.level.lower(),
    )


if __name__ == "__main__":
    main()
