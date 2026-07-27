"""Schema for exposing a sanitized configuration snapshot via the API.

This is deliberately a *separate* model from
:class:`src.config.settings.Settings` rather than reusing it directly: it
lets us control exactly what configuration is safe to expose over HTTP
(e.g. no filesystem paths, no future secret values) without risking an
accidental leak if new sensitive fields are added to ``Settings`` later.
"""

from __future__ import annotations

from pydantic import BaseModel


class ConfigurationSnapshot(BaseModel):
    """A safe-to-expose subset of the application configuration.

    Attributes:
        environment: The active environment (``development``/``testing``/
            ``production``).
        project_name: Display name of the project.
        project_version: Semantic version of the project.
        api_version: Version reported by the API layer.
        feature_flags: Currently enabled feature flags.
    """

    environment: str
    project_name: str
    project_version: str
    api_version: str
    feature_flags: dict[str, bool]


__all__ = ["ConfigurationSnapshot"]
