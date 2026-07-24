"""Integration tests exercising the FastAPI application end-to-end.

These tests use Starlette's ``TestClient`` to send real HTTP requests
through the full middleware stack and routing layer, rather than calling
route handlers directly.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.config import get_settings

pytestmark = pytest.mark.integration


@pytest.fixture()
def client() -> TestClient:
    """Provide a TestClient wrapping a freshly-created FastAPI app."""
    app = create_app()
    return TestClient(app)


class TestHealthEndpoint:
    """Integration tests for GET /api/v1/health."""

    def test_health_check_returns_ok(self, client: TestClient) -> None:
        settings = get_settings()

        response = client.get(f"{settings.api.prefix}/health")

        assert response.status_code == 200
        assert response.json() == {"status": "ok"}

    def test_health_check_response_includes_request_id(self, client: TestClient) -> None:
        settings = get_settings()

        response = client.get(f"{settings.api.prefix}/health")

        assert "X-Request-ID" in response.headers


class TestVersionEndpoint:
    """Integration tests for GET /api/v1/version."""

    def test_version_reports_project_metadata(self, client: TestClient) -> None:
        settings = get_settings()

        response = client.get(f"{settings.api.prefix}/version")

        assert response.status_code == 200
        payload = response.json()
        assert payload["project_name"] == settings.project.name
        assert payload["environment"] == settings.environment


class TestConfigEndpoint:
    """Integration tests for GET /api/v1/config."""

    def test_config_returns_sanitized_snapshot(self, client: TestClient) -> None:
        settings = get_settings()

        response = client.get(f"{settings.api.prefix}/config")

        assert response.status_code == 200
        payload = response.json()
        assert payload["environment"] == settings.environment
        assert "feature_flags" in payload
        assert "root_dir" not in payload


class TestOpenAPIDocs:
    """Integration tests verifying OpenAPI/Swagger documentation is served."""

    def test_openapi_schema_is_available(self, client: TestClient) -> None:
        settings = get_settings()

        response = client.get(settings.api.openapi_url)

        assert response.status_code == 200
        assert response.json()["info"]["title"] == settings.api.title

    def test_swagger_ui_is_available(self, client: TestClient) -> None:
        settings = get_settings()

        response = client.get(settings.api.docs_url)

        assert response.status_code == 200
