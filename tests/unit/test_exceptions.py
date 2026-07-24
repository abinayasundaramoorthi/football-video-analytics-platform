"""Unit tests for src.exceptions."""

from __future__ import annotations

import pytest

from src.exceptions import ConfigurationError, FootballTacticalIntelligenceError, ValidationError

pytestmark = pytest.mark.unit


class TestExceptionHierarchy:
    """Tests for the shared exception base class and its subclasses."""

    def test_custom_exceptions_inherit_base(self) -> None:
        assert issubclass(ConfigurationError, FootballTacticalIntelligenceError)
        assert issubclass(ValidationError, FootballTacticalIntelligenceError)

    def test_to_dict_contains_expected_keys(self) -> None:
        error = ValidationError("bad input", details={"field": "confidence"})

        payload = error.to_dict()

        assert payload["error_type"] == "ValidationError"
        assert payload["message"] == "bad input"
        assert payload["details"] == {"field": "confidence"}

    def test_default_details_is_empty_dict(self) -> None:
        error = ConfigurationError("missing file")

        assert error.details == {}

    def test_http_status_code_is_set_per_type(self) -> None:
        assert ValidationError("x").http_status_code == 422
        assert ConfigurationError("x").http_status_code == 500
