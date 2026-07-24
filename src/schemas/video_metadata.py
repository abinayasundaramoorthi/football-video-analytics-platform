"""Schema describing metadata extracted from a source video file."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, computed_field


class VideoMetadata(BaseModel):
    """Metadata describing a single source video file.

    Attributes:
        file_path: Absolute or relative path to the video file on disk.
        fps: Frames per second reported by the video container.
        frame_count: Total number of frames in the video.
        width: Frame width in pixels.
        height: Frame height in pixels.
        duration_seconds: Total playback duration, in seconds.
    """

    model_config = ConfigDict(frozen=True)

    file_path: Path
    fps: float = Field(gt=0)
    frame_count: int = Field(gt=0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    duration_seconds: float = Field(gt=0)

    @computed_field  # type: ignore[misc]
    @property
    def resolution(self) -> str:
        """Human-readable ``WIDTHxHEIGHT`` resolution string."""
        return f"{self.width}x{self.height}"


__all__ = ["VideoMetadata"]
