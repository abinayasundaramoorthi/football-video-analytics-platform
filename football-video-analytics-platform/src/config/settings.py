"""Strongly-typed, validated application settings.

This module is the single source of truth for configuration in the
platform. It combines two layers, in increasing order of precedence:

1. YAML files (``configs/base.yaml`` merged with ``configs/{env}.yaml``),
   loaded via :func:`src.config.loader.load_yaml_config`.
2. Environment variables (and an optional ``.env`` file), applied on top of
   the YAML values using ``pydantic-settings``.

Nothing in the codebase should read ``os.environ`` or parse YAML directly;
everything must go through :func:`get_settings`.

Environment variable overrides use the ``FTIP_`` prefix with ``__`` as the
nested delimiter, e.g.::

    FTIP_API__PORT=9000
    FTIP_DETECTION__CONFIDENCE_THRESHOLD=0.5
    FTIP_LOGGING__LEVEL=DEBUG

The active environment itself is selected via the plain ``ENVIRONMENT``
variable (default: ``development``), and the configuration directory via
``CONFIG_DIR`` (default: ``configs``), both read *before* Pydantic Settings
is constructed since they determine which YAML files to load.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Type

from pydantic import BaseModel, Field
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)

from src.config.loader import VALID_ENVIRONMENTS, load_yaml_config
from src.exceptions import ConfigurationError

#: Repository root, computed relative to this file (src/config/settings.py).
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]


class ProjectSettings(BaseModel):
    """Metadata describing the project itself."""

    name: str
    version: str
    description: str


class PathSettings(BaseModel):
    """Filesystem locations used across the platform.

    All paths are relative to :data:`PROJECT_ROOT` unless already absolute,
    and are resolved to absolute :class:`~pathlib.Path` objects for
    convenient, unambiguous use everywhere else in the codebase.
    """

    root_dir: Path = Field(default=Path("."))
    data_dir: Path
    raw_data_dir: Path
    processed_data_dir: Path
    sample_data_dir: Path
    models_dir: Path
    weights_dir: Path
    outputs_dir: Path
    reports_dir: Path
    logs_dir: Path
    assets_dir: Path
    videos_dir: Path

    def resolved(self, field_name: str) -> Path:
        """Return an absolute, project-root-relative path for ``field_name``."""
        raw_value = Path(getattr(self, field_name))
        return raw_value if raw_value.is_absolute() else (PROJECT_ROOT / raw_value).resolve()


class LoggingSettings(BaseModel):
    """Loguru-backed logging configuration."""

    level: str = "INFO"
    console_enabled: bool = True
    file_enabled: bool = True
    file_name: str = "app.log"
    error_file_name: str = "error.log"
    rotation: str = "10 MB"
    retention: str = "14 days"
    compression: str = "zip"
    format: str
    backtrace: bool = True
    diagnose: bool = False
    serialize: bool = False


class CORSSettings(BaseModel):
    """CORS middleware configuration for the FastAPI application."""

    allow_origins: List[str] = Field(default_factory=lambda: ["*"])
    allow_credentials: bool = True
    allow_methods: List[str] = Field(default_factory=lambda: ["*"])
    allow_headers: List[str] = Field(default_factory=lambda: ["*"])


class APISettings(BaseModel):
    """FastAPI application configuration."""

    title: str
    description: str
    version: str
    host: str = "0.0.0.0"
    port: int = 8000
    reload: bool = False
    workers: int = 1
    prefix: str = "/api/v1"
    docs_url: str = "/docs"
    redoc_url: str = "/redoc"
    openapi_url: str = "/openapi.json"
    cors: CORSSettings = Field(default_factory=CORSSettings)
    request_logging_enabled: bool = True


class DashboardSettings(BaseModel):
    """Streamlit dashboard configuration."""

    title: str
    page_icon: str = ":soccer:"
    layout: str = "wide"
    initial_sidebar_state: str = "expanded"
    host: str = "0.0.0.0"
    port: int = 8501
    theme: str = "dark"


class VideoSettings(BaseModel):
    """Video ingestion / processing configuration."""

    default_fps: int = 30
    max_resolution_width: int = 1920
    max_resolution_height: int = 1080
    supported_formats: List[str] = Field(default_factory=lambda: [".mp4"])
    frame_buffer_size: int = 128


class DetectionSettings(BaseModel):
    """Object detection model configuration."""

    model_variant: str = "yolov8n"
    weights_path: Optional[str] = None
    model_name: str
    confidence_threshold: float = Field(ge=0.0, le=1.0)
    iou_threshold: float = Field(ge=0.0, le=1.0)
    device: str = "auto"
    image_size: int = Field(default=640, gt=0)
    batch_size: int = Field(default=8, gt=0)
    half_precision: bool = False
    max_detections: int = 300
    frame_skip: int = Field(default=0, ge=0)
    classes: List[str] = Field(default_factory=list)
    class_mapping: Dict[str, str] = Field(default_factory=dict)


class OutputSettings(BaseModel):
    """Locations and toggles for detection pipeline output artifacts."""

    base_dir: Path = Path("outputs")
    annotated_video_dir: Path = Path("outputs/videos")
    annotated_image_dir: Path = Path("outputs/images")
    json_dir: Path = Path("outputs/predictions/json")
    csv_dir: Path = Path("outputs/predictions/csv")
    save_json: bool = True
    save_csv: bool = True
    save_annotated_video: bool = True
    save_annotated_image: bool = True
    video_codec: str = "mp4v"

    def resolved(self, field_name: str) -> Path:
        """Return an absolute, project-root-relative path for ``field_name``."""
        raw_value = Path(getattr(self, field_name))
        return raw_value if raw_value.is_absolute() else (PROJECT_ROOT / raw_value).resolve()


class DrawingSettings(BaseModel):
    """Configuration for the frame annotation / drawing engine."""

    box_thickness: int = Field(default=2, gt=0)
    font_scale: float = Field(default=0.5, gt=0)
    font_thickness: int = Field(default=1, gt=0)
    show_confidence: bool = True
    show_hud: bool = True
    ball_highlight_radius: int = Field(default=14, gt=0)
    colors: Dict[str, List[int]] = Field(default_factory=dict)


class TrackingSettings(BaseModel):
    """Multi-object tracking configuration."""

    algorithm: str = "bytetrack"
    track_thresh: float = Field(ge=0.0, le=1.0)
    track_buffer: int = 30
    match_thresh: float = Field(ge=0.0, le=1.0)
    frame_rate: int = 30
    min_box_area: float = 10.0


class HomographySettings(BaseModel):
    """Pitch calibration / homography configuration."""

    pitch_length_m: float = 105.0
    pitch_width_m: float = 68.0
    keypoint_confidence_threshold: float = Field(ge=0.0, le=1.0, default=0.5)
    calibration_method: str = "manual"


class FormationSettings(BaseModel):
    """Formation detection configuration."""

    update_interval_frames: int = 150
    clustering_method: str = "kmeans"
    num_lines: int = 4
    smoothing_window: int = 5


class AnalyticsSettings(BaseModel):
    """Match analytics configuration."""

    possession_window_seconds: int = 5
    speed_smoothing_window: int = 3
    heatmap_grid_size: int = 50


class FeatureFlags(BaseModel):
    """Boolean toggles for gradually rolling out functionality."""

    enable_gpu: bool = False
    enable_experimental_models: bool = False
    enable_debug_overlays: bool = False


class Settings(BaseSettings):
    """Root settings object aggregating every configuration section.

    Instances should not be constructed directly; use :func:`get_settings`,
    which handles YAML loading, environment selection, and caching.
    """

    model_config = SettingsConfigDict(
        env_prefix="FTIP_",
        env_nested_delimiter="__",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    environment: str = "development"
    project: ProjectSettings
    paths: PathSettings
    logging: LoggingSettings
    api: APISettings
    dashboard: DashboardSettings
    video: VideoSettings
    detection: DetectionSettings
    output: OutputSettings
    drawing: DrawingSettings
    tracking: TrackingSettings
    homography: HomographySettings
    formation: FormationSettings
    analytics: AnalyticsSettings
    feature_flags: FeatureFlags

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: Type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> Tuple[PydanticBaseSettingsSource, ...]:
        """Give environment variables precedence over YAML-derived values.

        Default `pydantic-settings` precedence favors ``init_settings``
        (i.e. the YAML dict we pass in) over environment variables. The
        platform's requirement is the opposite: env vars must be able to
        override YAML for containerized / CI deployments. Reordering the
        returned tuple so that ``env_settings`` and ``dotenv_settings`` come
        before ``init_settings`` achieves that.
        """
        return (
            env_settings,
            dotenv_settings,
            init_settings,
            file_secret_settings,
        )


def _resolve_environment() -> str:
    """Determine the active environment from the ``ENVIRONMENT`` variable."""
    environment = os.getenv("ENVIRONMENT", "development").strip().lower()
    if environment not in VALID_ENVIRONMENTS:
        raise ConfigurationError(
            f"Invalid ENVIRONMENT '{environment}'. Must be one of {sorted(VALID_ENVIRONMENTS)}.",
            details={"environment": environment},
        )
    return environment


def _resolve_config_dir() -> Path:
    """Determine the configuration directory from the ``CONFIG_DIR`` variable."""
    config_dir = os.getenv("CONFIG_DIR", "configs")
    path = Path(config_dir)
    return path if path.is_absolute() else (PROJECT_ROOT / path)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Build, validate, and cache the application :class:`Settings`.

    The result is cached (per process) because settings are expensive to
    build (disk I/O + validation) and are conceptually immutable for the
    lifetime of the process. Tests that need a fresh instance should call
    ``get_settings.cache_clear()`` first.

    Returns:
        The fully validated, environment-aware :class:`Settings` instance.

    Raises:
        ConfigurationError: If the YAML files are missing/invalid or the
            merged configuration fails Pydantic validation.
    """
    environment = _resolve_environment()
    config_dir = _resolve_config_dir()

    merged_config = load_yaml_config(config_dir=config_dir, environment=environment)
    merged_config.setdefault("environment", environment)

    try:
        return Settings(**merged_config)
    except Exception as exc:  # re-raised as a domain exception
        raise ConfigurationError(
            "Failed to validate application settings.",
            details={"environment": environment, "config_dir": str(config_dir), "error": str(exc)},
        ) from exc
