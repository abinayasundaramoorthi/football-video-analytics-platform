"""Schemas describing asynchronous detection job state.

Video detection can take longer than a single HTTP request/response cycle
should reasonably block on, so ``POST /detect/video`` runs processing as a
background task and hands back a job the client can poll via
``GET /detect/status/{job_id}``. These schemas describe that job's
lifecycle; the in-memory registry that stores instances of them lives in
:mod:`src.services.job_registry`.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Optional
from uuid import UUID, uuid4

from pydantic import BaseModel, Field

from src.schemas.detection_result import VideoDetectionResult


class JobStatus(str, Enum):
    """Lifecycle states of an asynchronous detection job."""

    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class DetectionJob(BaseModel):
    """State of a single asynchronous video detection job.

    Attributes:
        job_id: Unique identifier for this job.
        status: Current lifecycle state.
        source_filename: Original filename of the uploaded video.
        created_at: When the job was created (UTC).
        updated_at: When the job's status was last updated (UTC).
        progress_frames_processed: Frames processed so far, if known.
        progress_total_frames: Total frames to process, if known.
        result: The completed detection result, once ``status`` is
            ``COMPLETED``.
        error_message: A human-readable error description, if ``status``
            is ``FAILED``.
    """

    job_id: UUID = Field(default_factory=uuid4)
    status: JobStatus = JobStatus.PENDING
    source_filename: str
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)
    progress_frames_processed: int = Field(default=0, ge=0)
    progress_total_frames: int = Field(default=0, ge=0)
    result: Optional[VideoDetectionResult] = None
    error_message: Optional[str] = None


__all__ = ["JobStatus", "DetectionJob"]
