"""Base exception hierarchy for the Football Tactical Intelligence Platform.

Every custom exception in the platform inherits from
:class:`FootballTacticalIntelligenceError`. This gives us a single point to:

* attach structured context (a ``details`` dictionary) to any error,
* guarantee every raised error is logged with a full stack trace,
* allow calling code (FastAPI exception handlers, Streamlit pages, CLI
  scripts) to catch a single base type when it only cares about "did our
  domain code fail" versus "did something unexpected fail".

Design notes
------------
The class intentionally does *not* import :mod:`src.utils.logger` at module
import time when logging is unavailable (e.g. during very early bootstrap),
to avoid circular imports. Logging is performed lazily using stdlib
``logging`` as a safe fallback if Loguru has not been configured yet.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

_fallback_logger = logging.getLogger(__name__)


class FootballTacticalIntelligenceError(Exception):
    """Root exception for every error raised by this platform.

    Attributes:
        message: Human readable description of the failure.
        details: Optional structured context (field name, values, ids, ...)
            useful for debugging and for API error responses.
    """

    #: Default HTTP status code suggested when this error surfaces through
    #: the API layer. Subclasses may override this.
    http_status_code: int = 500

    def __init__(
        self,
        message: str,
        *,
        details: Optional[Dict[str, Any]] = None,
        log: bool = True,
    ) -> None:
        """Initialize the exception and optionally log it immediately.

        Args:
            message: Human readable error message.
            details: Optional dictionary with additional structured context.
            log: Whether to log the exception at creation time. Defaults to
                ``True`` so that errors are never silently swallowed.
        """
        super().__init__(message)
        self.message = message
        self.details: Dict[str, Any] = details or {}

        if log:
            self._log_error()

    def _log_error(self) -> None:
        """Log the exception using Loguru if configured, else stdlib logging."""
        try:
            # Imported lazily to avoid circular imports at module load time.
            from src.utils.logger import get_logger

            logger = get_logger(self.__class__.__module__)
            logger.opt(exception=True).error(
                "{name}: {message} | details={details}",
                name=self.__class__.__name__,
                message=self.message,
                details=self.details,
            )
        except Exception:  # noqa: BLE001 - logging must never crash the app
            _fallback_logger.exception(
                "%s: %s | details=%s", self.__class__.__name__, self.message, self.details
            )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the exception into an API-friendly dictionary.

        Returns:
            A dictionary containing the error type, message, and details.
        """
        return {
            "error_type": self.__class__.__name__,
            "message": self.message,
            "details": self.details,
        }

    def __str__(self) -> str:  # pragma: no cover - trivial
        return f"{self.__class__.__name__}: {self.message}"
