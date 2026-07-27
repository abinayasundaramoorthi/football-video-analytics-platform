"""Health check endpoint.

Used by container orchestrators (Docker healthchecks, k8s liveness/readiness
probes) and uptime monitors to verify the API process is alive.
"""

from __future__ import annotations

from fastapi import APIRouter
from pydantic import BaseModel

router = APIRouter(tags=["Health"])


class HealthResponse(BaseModel):
    """Response body for the health check endpoint."""

    status: str


@router.get("/health", response_model=HealthResponse, summary="Liveness/readiness probe")
async def health_check() -> HealthResponse:
    """Return a simple liveness indicator.

    Returns:
        A :class:`HealthResponse` with ``status="ok"`` when the process is
        able to serve requests.
    """
    return HealthResponse(status="ok")


__all__ = ["router"]
