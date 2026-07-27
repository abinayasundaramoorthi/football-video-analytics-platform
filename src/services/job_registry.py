"""In-memory registry for asynchronous detection job state.

This is intentionally a simple, process-local, thread-safe dictionary
rather than a Redis/Celery-backed task queue. It is sufficient for a
single-process API deployment (matching the ``api.workers`` default of
``1`` in ``configs/base.yaml``) and keeps Phase 2 free of new
infrastructure dependencies. Swapping this for a distributed job queue in
a later phase would only require changing this module, since the API
router depends on :class:`JobRegistry`'s interface, not its storage
mechanism.
"""

from __future__ import annotations

import threading
from datetime import datetime
from typing import Dict, Optional
from uuid import UUID

from src.exceptions import ValidationError
from src.schemas.detection_result import VideoDetectionResult
from src.schemas.job import DetectionJob, JobStatus
from src.utils.logger import get_logger

logger = get_logger(__name__)


class JobRegistry:
    """Thread-safe, in-memory store of :class:`~src.schemas.job.DetectionJob` state."""

    def __init__(self) -> None:
        self._jobs: Dict[UUID, DetectionJob] = {}
        self._lock = threading.Lock()

    def create_job(self, source_filename: str) -> DetectionJob:
        """Create and register a new pending job.

        Args:
            source_filename: Original filename of the uploaded video.

        Returns:
            The newly created :class:`~src.schemas.job.DetectionJob`.
        """
        job = DetectionJob(source_filename=source_filename)
        with self._lock:
            self._jobs[job.job_id] = job
        logger.info("Detection job created | job_id={job_id}", job_id=str(job.job_id))
        return job

    def get_job(self, job_id: UUID) -> DetectionJob:
        """Retrieve a job by ID.

        Args:
            job_id: The job's unique identifier.

        Returns:
            The matching :class:`~src.schemas.job.DetectionJob`.

        Raises:
            ValidationError: If no job with ``job_id`` exists.
        """
        with self._lock:
            job = self._jobs.get(job_id)
        if job is None:
            raise ValidationError(
                f"No detection job found with id '{job_id}'.",
                details={"job_id": str(job_id)},
            )
        return job

    def mark_processing(self, job_id: UUID) -> None:
        """Transition a job to the ``PROCESSING`` state."""
        self._update(job_id, status=JobStatus.PROCESSING)

    def update_progress(self, job_id: UUID, frames_processed: int, total_frames: int) -> None:
        """Update a job's progress counters.

        Args:
            job_id: The job's unique identifier.
            frames_processed: Frames processed so far.
            total_frames: Total frames expected.
        """
        self._update(
            job_id,
            progress_frames_processed=frames_processed,
            progress_total_frames=total_frames,
        )

    def mark_completed(self, job_id: UUID, result: VideoDetectionResult) -> None:
        """Transition a job to the ``COMPLETED`` state with its result."""
        self._update(job_id, status=JobStatus.COMPLETED, result=result)
        logger.info("Detection job completed | job_id={job_id}", job_id=str(job_id))

    def mark_failed(self, job_id: UUID, error_message: str) -> None:
        """Transition a job to the ``FAILED`` state with an error message."""
        self._update(job_id, status=JobStatus.FAILED, error_message=error_message)
        logger.error(
            "Detection job failed | job_id={job_id} error={error}",
            job_id=str(job_id),
            error=error_message,
        )

    def _update(self, job_id: UUID, **fields: object) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            updated = job.model_copy(update={**fields, "updated_at": datetime.utcnow()})
            self._jobs[job_id] = updated


_registry: Optional[JobRegistry] = None
_registry_lock = threading.Lock()


def get_job_registry() -> JobRegistry:
    """Return the process-wide singleton :class:`JobRegistry`.

    Returns:
        The shared :class:`JobRegistry` instance.
    """
    global _registry
    if _registry is None:
        with _registry_lock:
            if _registry is None:
                _registry = JobRegistry()
    return _registry


__all__ = ["JobRegistry", "get_job_registry"]
