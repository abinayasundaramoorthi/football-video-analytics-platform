"""Version endpoint.

Exposes the project's semantic version and active environment, useful for
verifying which build is deployed without needing shell access.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from src.api.dependencies import get_api_settings
from src.config import Settings

router = APIRouter(tags=["Version"])


class VersionResponse(BaseModel):
    """Response body for the version endpoint."""

    project_name: str
    project_version: str
    api_version: str
    environment: str


@router.get("/version", response_model=VersionResponse, summary="Report build/version info")
async def get_version(settings: Settings = Depends(get_api_settings)) -> VersionResponse:
    """Return the project's version metadata.

    Args:
        settings: Injected application settings.

    Returns:
        A :class:`VersionResponse` describing the running build.
    """
    return VersionResponse(
        project_name=settings.project.name,
        project_version=settings.project.version,
        api_version=settings.api.version,
        environment=settings.environment,
    )


__all__ = ["router"]
