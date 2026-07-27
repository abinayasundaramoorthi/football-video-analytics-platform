"""FastAPI application factory.

Follows the "application factory" pattern (`create_app()`) rather than a
module-level `app = FastAPI()` singleton, so that:

* Tests can construct isolated app instances with overridden dependencies.
* Multiple ASGI entry points (uvicorn, gunicorn workers, test clients) share
  identical, deterministic construction logic.

No business logic lives here - only wiring: settings, middleware, routers,
and OpenAPI metadata.
"""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.middleware import ErrorHandlingMiddleware, RequestLoggingMiddleware
from src.api.routers import config as config_router
from src.api.routers import detection as detection_router
from src.api.routers import health as health_router
from src.api.routers import version as version_router
from src.config import get_settings
from src.utils.logger import get_logger

logger = get_logger(__name__)


def register_routers(app: FastAPI, prefix: str) -> None:
    """Register all API routers under a common versioned prefix.

    Args:
        app: The FastAPI application instance.
        prefix: URL prefix all routers are mounted under (e.g. ``/api/v1``).
    """
    app.include_router(health_router.router, prefix=prefix)
    app.include_router(version_router.router, prefix=prefix)
    app.include_router(config_router.router, prefix=prefix)
    app.include_router(detection_router.router, prefix=prefix)


def register_middleware(app: FastAPI) -> None:
    """Register all middleware in the correct order.

    Middleware order matters: Starlette applies middleware in reverse
    registration order to *requests* and forward order to *responses*, so
    error handling is registered last to ensure it wraps everything else.

    Args:
        app: The FastAPI application instance.
    """
    settings = get_settings()

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.api.cors.allow_origins,
        allow_credentials=settings.api.cors.allow_credentials,
        allow_methods=settings.api.cors.allow_methods,
        allow_headers=settings.api.cors.allow_headers,
    )
    app.add_middleware(
        RequestLoggingMiddleware, enabled=settings.api.request_logging_enabled
    )
    app.add_middleware(ErrorHandlingMiddleware)


def create_app() -> FastAPI:
    """Construct and fully configure the FastAPI application.

    Returns:
        A ready-to-serve :class:`fastapi.FastAPI` instance with middleware,
        routers, and OpenAPI metadata configured from application settings.
    """
    settings = get_settings()

    app = FastAPI(
        title=settings.api.title,
        description=settings.api.description,
        version=settings.api.version,
        docs_url=settings.api.docs_url,
        redoc_url=settings.api.redoc_url,
        openapi_url=settings.api.openapi_url,
    )

    register_middleware(app)
    register_routers(app, prefix=settings.api.prefix)

    logger.info(
        "FastAPI application created | environment={environment} prefix={prefix}",
        environment=settings.environment,
        prefix=settings.api.prefix,
    )

    return app


#: Module-level ASGI application, used by `uvicorn src.api.app:app` and by
#: the `scripts/run_api.py` entry point.
app = create_app()

__all__ = ["create_app", "register_routers", "register_middleware", "app"]
