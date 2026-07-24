"""Configuration management package.

Usage::

    from src.config import get_settings

    settings = get_settings()
    print(settings.api.port)

See :mod:`src.config.settings` for the full schema and precedence rules
(YAML base -> YAML environment override -> environment variables / .env).
"""

from src.config.settings import Settings, get_settings

__all__ = ["Settings", "get_settings"]
