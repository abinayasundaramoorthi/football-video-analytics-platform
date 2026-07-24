#!/usr/bin/env python3
"""Entry-point script to run the Streamlit dashboard.

Usage::

    python scripts/run_dashboard.py

Wraps ``streamlit run`` so host/port come from configuration rather than
being hardcoded on the command line, keeping this consistent with
``scripts/run_api.py``.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_settings  # noqa: E402
from src.utils.logger import get_logger  # noqa: E402

logger = get_logger(__name__)


def main() -> None:
    """Launch the Streamlit dashboard using active settings."""
    settings = get_settings()
    dashboard_entrypoint = PROJECT_ROOT / "src" / "dashboard" / "app.py"

    command = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(dashboard_entrypoint),
        "--server.address",
        settings.dashboard.host,
        "--server.port",
        str(settings.dashboard.port),
    ]

    logger.info(
        "Starting dashboard | host={host} port={port}",
        host=settings.dashboard.host,
        port=settings.dashboard.port,
    )

    subprocess.run(command, check=True, cwd=PROJECT_ROOT)


if __name__ == "__main__":
    main()
