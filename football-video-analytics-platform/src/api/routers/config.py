"""Configuration endpoint.

Exposes a sanitized snapshot of the active configuration - useful for
support/debugging and for the Streamlit dashboard's "Settings" page to
confirm which environment/feature-flags the API is currently running with.
Sensitive or overly detailed configuration (filesystem paths, internal
tuning parameters) is intentionally excluded; see
:class:`src.schemas.configuration.ConfigurationSnapshot`.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends

from src.api.dependencies import get_api_settings
from src.config import Settings
from src.schemas.configuration import ConfigurationSnapshot

router = APIRouter(tags=["Configuration"])


@router.get(
    "/config",
    response_model=ConfigurationSnapshot,
    summary="Return a sanitized configuration snapshot",
)
async def get_configuration(
    settings: Settings = Depends(get_api_settings),
) -> ConfigurationSnapshot:
    """Return a sanitized snapshot of the currently active configuration.

    Args:
        settings: Injected application settings.

    Returns:
        A :class:`~src.schemas.configuration.ConfigurationSnapshot`.
    """
    return ConfigurationSnapshot(
        environment=settings.environment,
        project_name=settings.project.name,
        project_version=settings.project.version,
        api_version=settings.api.version,
        feature_flags=settings.feature_flags.model_dump(),
    )


__all__ = ["router"]
