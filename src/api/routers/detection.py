"""Detection endpoints: run YOLO-based detection over videos and images.

Video processing can comfortably exceed a single request/response cycle, so
``POST /detect/video`` enqueues a background job (see
:mod:`src.services.job_registry`) and returns immediately with a job ID;
clients poll ``GET /detect/status/{job_id}`` for progress and the final
result. Image detection is fast enough to run synchronously, so
``POST /detect/image`` returns its result directly.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from uuid import UUID

from fastapi import APIRouter, BackgroundTasks, Depends, File, UploadFile
from pydantic import BaseModel

from src.api.dependencies import get_api_detection_services, get_api_job_registry, get_api_settings
from src.config import Settings
from src.detection.yolo_detector import VARIANT_WEIGHTS
from src.exceptions import ValidationError
from src.schemas.detection_result import DetectionSummary, FrameDetectionResult
from src.schemas.job import DetectionJob
from src.services import DetectionServices, JobRegistry
from src.utils.constants import DetectionClass
from src.utils.filesystem import ensure_directory, safe_filename
from src.utils.helpers import timestamp_slug
from src.utils.logger import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/detect", tags=["Detection"])


class ImageDetectionResponse(BaseModel):
    """Response body for a synchronous single-image detection request."""

    result: FrameDetectionResult
    summary: DetectionSummary


class ModelInfo(BaseModel):
    """Description of one selectable detection model variant."""

    variant: str
    default_weights: str
    is_active: bool


class ModelsResponse(BaseModel):
    """Response body listing available and currently active detection models."""

    active_variant: str
    active_device: str
    available_variants: list[ModelInfo]


class ClassesResponse(BaseModel):
    """Response body listing detection classes."""

    configured_classes: list[str]
    canonical_classes: list[str]


def _persist_upload(upload: UploadFile, destination_dir: Path) -> Path:
    """Save an uploaded file to disk under a unique, timestamped filename.

    Args:
        upload: The incoming multipart file upload.
        destination_dir: Directory the file should be written to.

    Returns:
        Path to the saved file on disk.

    Raises:
        ValidationError: If ``upload`` has no filename.
    """
    if not upload.filename:
        raise ValidationError("Uploaded file is missing a filename.")

    ensure_directory(destination_dir)
    suffix = Path(upload.filename).suffix
    filename = safe_filename(f"upload_{timestamp_slug()}{suffix}")
    destination_path = destination_dir / filename

    with destination_path.open("wb") as buffer:
        shutil.copyfileobj(upload.file, buffer)

    logger.info(
        "Upload persisted | original={original} saved_to={saved}",
        original=upload.filename,
        saved=str(destination_path),
    )
    return destination_path


def _run_video_detection_job(
    job_id: UUID,
    video_path: Path,
    services: DetectionServices,
    registry: JobRegistry,
    settings: Settings,
) -> None:
    """Background task: process a video end-to-end and update the job registry.

    Args:
        job_id: Identifier of the job being processed.
        video_path: Path to the previously-persisted uploaded video.
        services: The wired detection services bundle.
        registry: The job registry to report progress/completion to.
        settings: Active application settings (export toggles/paths).
    """
    registry.mark_processing(job_id)

    def _on_progress(frames_processed: int, total_frames: int) -> None:
        registry.update_progress(job_id, frames_processed, total_frames)

    try:
        result = services.video_service.process_video(
            video_path, progress_callback=_on_progress
        )

        json_export_path = None
        csv_export_path = None
        if settings.output.save_json:
            json_export_path = services.exporter.to_json(
                result, settings.output.resolved("json_dir")
            )
        if settings.output.save_csv:
            csv_export_path = services.exporter.to_csv(
                result, settings.output.resolved("csv_dir")
            )

        if json_export_path is not None or csv_export_path is not None:
            result = result.model_copy(
                update={
                    "json_export_path": json_export_path,
                    "csv_export_path": csv_export_path,
                }
            )

        registry.mark_completed(job_id, result)
    except Exception as exc:  # background task boundary: must not raise
        logger.exception("Video detection job failed | job_id={job_id}", job_id=str(job_id))
        registry.mark_failed(job_id, str(exc))


@router.post(
    "/video",
    response_model=DetectionJob,
    status_code=202,
    summary="Submit a video for asynchronous detection processing",
)
async def detect_video(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(..., description="Video file (mp4/avi/mov/mkv)"),
    settings: Settings = Depends(get_api_settings),
    services: DetectionServices = Depends(get_api_detection_services),
    registry: JobRegistry = Depends(get_api_job_registry),
) -> DetectionJob:
    """Accept a video upload and enqueue it for background detection processing.

    Args:
        background_tasks: FastAPI's background task runner.
        file: The uploaded video file.
        settings: Injected application settings.
        services: Injected, wired detection services bundle.
        registry: Injected job registry.

    Returns:
        A :class:`~src.schemas.job.DetectionJob` in the ``PENDING`` state.
        Poll ``GET /detect/status/{job_id}`` for progress and results.
    """
    video_path = _persist_upload(file, settings.paths.resolved("raw_data_dir"))
    services.validator.validate_video(video_path)

    job = registry.create_job(source_filename=file.filename or video_path.name)
    background_tasks.add_task(
        _run_video_detection_job, job.job_id, video_path, services, registry, settings
    )
    return job


@router.get(
    "/status/{job_id}",
    response_model=DetectionJob,
    summary="Poll the status/result of a submitted video detection job",
)
async def get_detection_status(
    job_id: UUID, registry: JobRegistry = Depends(get_api_job_registry)
) -> DetectionJob:
    """Return the current state of a previously submitted video detection job.

    Args:
        job_id: Identifier returned by ``POST /detect/video``.
        registry: Injected job registry.

    Returns:
        The current :class:`~src.schemas.job.DetectionJob` state.

    Raises:
        ValidationError: If no job with ``job_id`` exists (mapped to a 422
            response by the platform's error-handling middleware).
    """
    return registry.get_job(job_id)


@router.post(
    "/image",
    response_model=ImageDetectionResponse,
    summary="Run synchronous detection on a single image",
)
async def detect_image(
    file: UploadFile = File(..., description="Image file (jpg/png/bmp/webp)"),
    settings: Settings = Depends(get_api_settings),
    services: DetectionServices = Depends(get_api_detection_services),
) -> ImageDetectionResponse:
    """Accept an image upload and run detection on it synchronously.

    Args:
        file: The uploaded image file.
        settings: Injected application settings.
        services: Injected, wired detection services bundle.

    Returns:
        An :class:`ImageDetectionResponse` with the frame's detections and a
        one-frame summary.
    """
    image_path = _persist_upload(file, settings.paths.resolved("raw_data_dir"))
    result = services.image_service.process_image(image_path)
    summary = services.statistics.summarize([result])
    return ImageDetectionResponse(result=result, summary=summary)


@router.get(
    "/models",
    response_model=ModelsResponse,
    summary="List available detection model variants",
)
async def list_models(settings: Settings = Depends(get_api_settings)) -> ModelsResponse:
    """Return the detection model variants supported by the platform.

    Args:
        settings: Injected application settings.

    Returns:
        A :class:`ModelsResponse` describing available variants and which
        one is currently active.
    """
    active_variant = settings.detection.model_variant
    return ModelsResponse(
        active_variant=active_variant,
        active_device=settings.detection.device,
        available_variants=[
            ModelInfo(
                variant=variant,
                default_weights=weights,
                is_active=(variant == active_variant),
            )
            for variant, weights in VARIANT_WEIGHTS.items()
        ],
    )


@router.get(
    "/classes",
    response_model=ClassesResponse,
    summary="List supported detection classes",
)
async def list_classes(settings: Settings = Depends(get_api_settings)) -> ClassesResponse:
    """Return the detection classes the platform recognizes.

    Args:
        settings: Injected application settings.

    Returns:
        A :class:`ClassesResponse` with the currently configured class
        allow-list and the full set of canonical classes the platform
        understands.
    """
    return ClassesResponse(
        configured_classes=list(settings.detection.classes),
        canonical_classes=[member.value for member in DetectionClass],
    )


__all__ = ["router"]
