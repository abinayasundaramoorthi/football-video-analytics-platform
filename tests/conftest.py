"""Shared Pytest fixtures and test-session bootstrap.

Setting ``ENVIRONMENT``/``CONFIG_DIR`` here, before any ``src`` module is
imported, guarantees every test run loads ``configs/testing.yaml``
regardless of the developer's shell environment or IDE test runner
configuration.
"""

from __future__ import annotations

import os

os.environ.setdefault("ENVIRONMENT", "testing")
os.environ.setdefault("CONFIG_DIR", "configs")

import pytest  # noqa: E402

from src.config import get_settings  # noqa: E402
from src.config.settings import Settings  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def _clear_settings_cache_once() -> None:
    """Ensure settings are (re)built fresh for the test session."""
    get_settings.cache_clear()


@pytest.fixture()
def settings() -> Settings:
    """Provide the validated, testing-environment application settings."""
    return get_settings()
