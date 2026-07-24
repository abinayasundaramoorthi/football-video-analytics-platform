"""YAML configuration loading and deep-merging utilities.

The platform's configuration is layered:

1. ``configs/base.yaml`` - defaults shared by every environment.
2. ``configs/{environment}.yaml`` - overrides for the active environment
   (``development``, ``testing``, or ``production``).
3. Environment variables (handled separately by :mod:`src.config.settings`
   via ``pydantic-settings``), which take the highest precedence.

This module is intentionally free of any FastAPI/Streamlit/Pydantic
dependency so it can be unit tested in isolation and reused by any entry
point (API, dashboard, scripts, notebooks).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import yaml

from src.exceptions import ConfigurationError

#: Name of the base configuration file that every environment inherits from.
BASE_CONFIG_FILENAME = "base.yaml"

#: Valid environment names accepted by the platform.
VALID_ENVIRONMENTS = frozenset({"development", "testing", "production"})


def _read_yaml_file(path: Path) -> Dict[str, Any]:
    """Read a single YAML file into a dictionary.

    Args:
        path: Path to the YAML file.

    Returns:
        Parsed YAML content as a dictionary. An empty file yields ``{}``.

    Raises:
        ConfigurationError: If the file does not exist or cannot be parsed.
    """
    if not path.is_file():
        raise ConfigurationError(
            f"Configuration file not found: {path}",
            details={"path": str(path)},
        )

    try:
        with path.open("r", encoding="utf-8") as file_handle:
            content = yaml.safe_load(file_handle) or {}
    except yaml.YAMLError as exc:
        raise ConfigurationError(
            f"Failed to parse YAML configuration file: {path}",
            details={"path": str(path), "yaml_error": str(exc)},
        ) from exc

    if not isinstance(content, dict):
        raise ConfigurationError(
            f"Configuration file must contain a mapping at the top level: {path}",
            details={"path": str(path), "parsed_type": type(content).__name__},
        )

    return content


def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge ``override`` into ``base`` without mutating inputs.

    Nested dictionaries are merged key-by-key; any other type (including
    lists) is replaced wholesale by the value from ``override``. This mirrors
    how most configuration-merge tools behave and keeps the semantics
    predictable for list-valued keys such as ``cors.allow_origins``.

    Args:
        base: The base dictionary (lower precedence).
        override: The dictionary whose values take precedence.

    Returns:
        A new, merged dictionary. Neither input is mutated.
    """
    merged: Dict[str, Any] = dict(base)

    for key, override_value in override.items():
        base_value = merged.get(key)
        if isinstance(base_value, dict) and isinstance(override_value, dict):
            merged[key] = deep_merge(base_value, override_value)
        else:
            merged[key] = override_value

    return merged


def load_yaml_config(config_dir: Path, environment: str) -> Dict[str, Any]:
    """Load and merge the base and environment-specific YAML configuration.

    Args:
        config_dir: Directory containing ``base.yaml`` and
            ``{environment}.yaml``.
        environment: One of ``development``, ``testing``, ``production``.

    Returns:
        The merged configuration dictionary (base overridden by environment).

    Raises:
        ConfigurationError: If ``environment`` is invalid or a required file
            is missing/unparsable.
    """
    if environment not in VALID_ENVIRONMENTS:
        raise ConfigurationError(
            f"Invalid environment '{environment}'. Must be one of {sorted(VALID_ENVIRONMENTS)}.",
            details={"environment": environment},
        )

    base_config = _read_yaml_file(config_dir / BASE_CONFIG_FILENAME)
    env_config = _read_yaml_file(config_dir / f"{environment}.yaml")

    return deep_merge(base_config, env_config)
