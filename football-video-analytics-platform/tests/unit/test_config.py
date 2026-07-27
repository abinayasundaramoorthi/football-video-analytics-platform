"""Unit tests for configuration loading, merging, and validation."""

from __future__ import annotations

import pytest

from src.config.loader import deep_merge, load_yaml_config
from src.config.settings import PROJECT_ROOT, get_settings
from src.exceptions import ConfigurationError

pytestmark = pytest.mark.unit


class TestDeepMerge:
    """Tests for src.config.loader.deep_merge."""

    def test_merges_nested_dicts(self) -> None:
        base = {"a": 1, "nested": {"x": 1, "y": 2}}
        override = {"nested": {"y": 99}}

        result = deep_merge(base, override)

        assert result == {"a": 1, "nested": {"x": 1, "y": 99}}

    def test_does_not_mutate_inputs(self) -> None:
        base = {"nested": {"x": 1}}
        override = {"nested": {"y": 2}}

        deep_merge(base, override)

        assert base == {"nested": {"x": 1}}
        assert override == {"nested": {"y": 2}}

    def test_override_replaces_lists_entirely(self) -> None:
        base = {"items": [1, 2, 3]}
        override = {"items": [9]}

        result = deep_merge(base, override)

        assert result == {"items": [9]}


class TestLoadYamlConfig:
    """Tests for src.config.loader.load_yaml_config."""

    def test_loads_and_merges_testing_environment(self) -> None:
        config = load_yaml_config(PROJECT_ROOT / "configs", "testing")

        assert config["environment"] == "testing"
        assert config["logging"]["level"] == "WARNING"

    def test_invalid_environment_raises(self) -> None:
        with pytest.raises(ConfigurationError):
            load_yaml_config(PROJECT_ROOT / "configs", "not-a-real-environment")


class TestGetSettings:
    """Tests for src.config.settings.get_settings."""

    def test_returns_cached_singleton(self) -> None:
        first = get_settings()
        second = get_settings()

        assert first is second

    def test_settings_expose_expected_sections(self, settings) -> None:
        assert settings.project.name
        assert settings.api.port > 0
        assert settings.dashboard.port > 0
        assert 0.0 <= settings.detection.confidence_threshold <= 1.0

    def test_paths_resolve_to_absolute(self, settings) -> None:
        resolved = settings.paths.resolved("logs_dir")

        assert resolved.is_absolute()
