"""API routers.

Each submodule exposes a single ``router: APIRouter``. New feature areas
(video upload, analysis, visualization) should follow the same pattern:
one router per bounded context, registered in
:func:`src.api.app.register_routers`.
"""

from src.api.routers import config, detection, health, version

__all__ = ["health", "version", "config", "detection"]
