"""Custom FastAPI middleware for request/response logging and error handling."""

from __future__ import annotations

import time
import uuid
from typing import Awaitable, Callable

from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.types import ASGIApp

from src.exceptions import FootballTacticalIntelligenceError
from src.utils.logger import get_logger

logger = get_logger(__name__)

RequestResponseEndpoint = Callable[[Request], Awaitable[Response]]


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """Logs every incoming request and its corresponding response.

    Each request is assigned a correlation ID (``X-Request-ID``) that is
    echoed back in the response headers and included in every log line for
    that request, making it possible to trace a single request through the
    logs even under concurrent load.
    """

    def __init__(self, app: ASGIApp, *, enabled: bool = True) -> None:
        """Initialize the middleware.

        Args:
            app: The ASGI application being wrapped.
            enabled: If ``False``, the middleware becomes a no-op passthrough
                (driven by ``api.request_logging_enabled`` in configuration).
        """
        super().__init__(app)
        self.enabled = enabled

    async def dispatch(
        self, request: Request, call_next: RequestResponseEndpoint
    ) -> Response:
        """Log the request, time it, log the response, and attach a request ID."""
        if not self.enabled:
            return await call_next(request)

        request_id = str(uuid.uuid4())
        start_time = time.perf_counter()

        logger.info(
            "Request started | id={id} method={method} path={path} client={client}",
            id=request_id,
            method=request.method,
            path=request.url.path,
            client=request.client.host if request.client else "unknown",
        )

        response = await call_next(request)

        elapsed_ms = (time.perf_counter() - start_time) * 1000
        response.headers["X-Request-ID"] = request_id

        logger.info(
            "Request finished | id={id} method={method} path={path} "
            "status={status} duration_ms={duration:.2f}",
            id=request_id,
            method=request.method,
            path=request.url.path,
            status=response.status_code,
            duration=elapsed_ms,
        )

        return response


class ErrorHandlingMiddleware(BaseHTTPMiddleware):
    """Catches unhandled domain exceptions and converts them to JSON responses.

    Domain exceptions (subclasses of
    :class:`~src.exceptions.base.FootballTacticalIntelligenceError`) are
    already logged when raised (see the base exception class), so this
    middleware focuses purely on producing a consistent, structured HTTP
    response rather than leaking a raw traceback to API clients.
    """

    async def dispatch(
        self, request: Request, call_next: RequestResponseEndpoint
    ) -> Response:
        """Run the request, converting domain exceptions into JSON error responses."""
        from fastapi.responses import JSONResponse

        try:
            return await call_next(request)
        except FootballTacticalIntelligenceError as exc:
            return JSONResponse(status_code=exc.http_status_code, content=exc.to_dict())


__all__ = ["RequestLoggingMiddleware", "ErrorHandlingMiddleware"]
