"""Video detection service: end-to-end detection over an entire video file."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, List, Optional

from src.config.settings import Settings
from src.detection.annotator import DetectionAnnotator
from src.detection.video_loader import VideoFrameLoader
from src.schemas.detection_result import FrameDetectionResult, VideoDetectionResult
from src.services.detection_service import DetectionService
from src.services.detection_validator import DetectionValidator
from src.utils.filesystem import ensure_directory, safe_filename
from src.utils.fps_counter import FPSCounter
from src.utils.helpers import timestamp_slug
from src.utils.logger import get_logger
from src.utils.video_writer import VideoWriter

logger = get_logger(__name__)

#: Signature for an optional progress callback: (frames_done, total_frames).
ProgressCallback = Callable[[int, int], None]


class VideoDetectionService:
    """Runs detection end-to-end over a video file: read, infer, annotate, export.

    Args:
        settings: The active application settings.
        detection_service: The underlying frame-level detection service.
        validator: Validates video inputs before processing.
        annotator: Renders detection overlays for the annotated video export.
    """

    def __init__(
        self,
        settings: Settings,
        detection_service: DetectionService,
        validator: DetectionValidator,
        annotator: DetectionAnnotator,
    ) -> None:
        self._settings = settings
        self._detection_service = detection_service
        self._validator = validator
        self._annotator = annotator

    def process_video(
        self,
        video_path: Path,
        *,
        save_annotated_video: bool | None = None,
        progress_callback: Optional[ProgressCallback] = None,
    ) -> VideoDetectionResult:
        """Run detection over every (non-skipped) frame of a video.

        Args:
            video_path: Path to the source video file.
            save_annotated_video: Whether to render and save an annotated
                copy of the video. Defaults to the configured
                ``output.save_annotated_video`` flag.
            progress_callback: Optional callable invoked periodically as
                ``callback(frames_processed, total_frames)``, e.g. to drive
                a Streamlit progress bar.

        Returns:
            A :class:`~src.schemas.detection_result.VideoDetectionResult`
            summarizing the run, including per-frame results and any export
            paths.

        Raises:
            ValidationError: If the video fails input validation.
            DetectionError: If detection inference fails.
            VideoProcessingError: If the video cannot be read or the
                annotated video cannot be written.
        """
        self._validator.validate_video(video_path)

        loader = VideoFrameLoader(
            video_path=video_path,
            supported_formats=self._settings.video.supported_formats,
            frame_skip=self._settings.detection.frame_skip,
        )
        metadata = loader.metadata

        should_save_video = (
            self._settings.output.save_annotated_video
            if save_annotated_video is None
            else save_annotated_video
        )

        video_writer: Optional[VideoWriter] = None
        annotated_video_path: Optional[Path] = None
        if should_save_video:
            annotated_video_path = self._build_output_path(
                self._settings.output.resolved("annotated_video_dir"),
                video_path.stem,
                extension=".mp4",
            )
            video_writer = VideoWriter(
                output_path=annotated_video_path,
                fps=metadata.fps,
                frame_size=(metadata.width, metadata.height),
                codec=self._settings.output.video_codec,
            )

        fps_counter = FPSCounter()
        frame_results: List[FrameDetectionResult] = []
        start_time = time.perf_counter()

        try:
            for frame_index, frame in loader.frames():
                timestamp_seconds = frame_index / metadata.fps
                result = self._detection_service.detect_frame(
                    frame=frame,
                    frame_number=frame_index,
                    timestamp_seconds=timestamp_seconds,
                    fps=metadata.fps,
                )
                frame_results.append(result)
                fps_counter.tick()

                if video_writer is not None:
                    annotated_frame = self._annotator.annotate_frame(
                        frame,
                        result.detections,
                        frame_number=frame_index,
                        fps=fps_counter.fps,
                    )
                    video_writer.write(annotated_frame)

                if progress_callback is not None:
                    progress_callback(len(frame_results), metadata.frame_count)
        finally:
            if video_writer is not None:
                video_writer.release()

        processing_time_seconds = time.perf_counter() - start_time

        logger.info(
            "Video processed | path={path} frames={frames} "
            "detections={detections} processing_time_s={time:.2f}",
            path=str(video_path),
            frames=len(frame_results),
            detections=sum(r.detection_count for r in frame_results),
            time=processing_time_seconds,
        )

        return VideoDetectionResult(
            video_path=video_path,
            model_name=self._detection_service.model_name,
            total_frames=len(frame_results),
            fps=metadata.fps,
            duration_seconds=metadata.duration_seconds,
            processing_time_seconds=processing_time_seconds,
            frame_results=frame_results,
            annotated_video_path=annotated_video_path,
        )

    def _build_output_path(self, directory: Path, base_name: str, extension: str) -> Path:
        """Build a unique, timestamped output path within ``directory``."""
        ensure_directory(directory)
        filename = safe_filename(f"{base_name}_{timestamp_slug()}{extension}")
        return directory / filename


__all__ = ["VideoDetectionService", "ProgressCallback"]
