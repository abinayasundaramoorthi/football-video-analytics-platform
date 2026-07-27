"""Exports detection results to JSON and CSV.

Kept separate from the detection services themselves so that adding a new
export format (e.g. Parquet, COCO-format JSON) never requires touching
detection logic - just adding a new method (or a new exporter class) here.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from src.exceptions import VideoProcessingError
from src.schemas.detection_result import FrameDetectionResult, VideoDetectionResult
from src.utils.filesystem import ensure_directory, safe_filename
from src.utils.helpers import timestamp_slug
from src.utils.logger import get_logger

logger = get_logger(__name__)


#: Column order for the flat, one-row-per-detection CSV export. Declared
#: explicitly so an empty result still produces a well-formed CSV with a
#: header row, rather than a zero-byte file that downstream tools can't parse.
_CSV_COLUMNS = [
    "frame_number",
    "timestamp_seconds",
    "fps",
    "model_name",
    "inference_time_ms",
    "detection_id",
    "class_name",
    "confidence",
    "x1",
    "y1",
    "x2",
    "y2",
    "image_width",
    "image_height",
]


class PredictionExporter:
    """Serializes :class:`VideoDetectionResult`/``FrameDetectionResult`` data to disk."""

    def to_json(self, result: VideoDetectionResult, output_dir: Path) -> Path:
        """Export a full video detection result to a JSON file.

        Args:
            result: The video detection result to export.
            output_dir: Directory the JSON file should be written to.

        Returns:
            Path to the written JSON file.

        Raises:
            VideoProcessingError: If the file cannot be written.
        """
        ensure_directory(output_dir)
        filename = safe_filename(f"{result.video_path.stem}_{timestamp_slug()}.json")
        output_path = output_dir / filename

        try:
            payload = json.loads(result.model_dump_json())
            output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except OSError as exc:
            raise VideoProcessingError(
                f"Failed to write JSON predictions to: {output_path}",
                details={"path": str(output_path), "error": str(exc)},
            ) from exc

        logger.info("Exported JSON predictions to {path}", path=str(output_path))
        return output_path

    def to_csv(self, result: VideoDetectionResult, output_dir: Path) -> Path:
        """Export a full video detection result to a flat CSV file (one row per detection).

        Args:
            result: The video detection result to export.
            output_dir: Directory the CSV file should be written to.

        Returns:
            Path to the written CSV file.

        Raises:
            VideoProcessingError: If the file cannot be written.
        """
        ensure_directory(output_dir)
        filename = safe_filename(f"{result.video_path.stem}_{timestamp_slug()}.csv")
        output_path = output_dir / filename

        rows = self._flatten_to_rows(result.frame_results, model_name=result.model_name)
        dataframe = pd.DataFrame(rows, columns=_CSV_COLUMNS)

        try:
            dataframe.to_csv(output_path, index=False)
        except OSError as exc:
            raise VideoProcessingError(
                f"Failed to write CSV predictions to: {output_path}",
                details={"path": str(output_path), "error": str(exc)},
            ) from exc

        logger.info("Exported CSV predictions to {path}", path=str(output_path))
        return output_path

    @staticmethod
    def _flatten_to_rows(
        frame_results: List[FrameDetectionResult], model_name: str
    ) -> List[Dict[str, Any]]:
        """Flatten per-frame detection results into one row per detection."""
        rows: List[Dict[str, Any]] = []
        for frame_result in frame_results:
            for detection in frame_result.detections:
                box = detection.bounding_box
                rows.append(
                    {
                        "frame_number": frame_result.frame_number,
                        "timestamp_seconds": frame_result.timestamp_seconds,
                        "fps": frame_result.fps,
                        "model_name": model_name,
                        "inference_time_ms": frame_result.inference_time_ms,
                        "detection_id": detection.detection_id,
                        "class_name": detection.class_name,
                        "confidence": detection.confidence,
                        "x1": box.x1,
                        "y1": box.y1,
                        "x2": box.x2,
                        "y2": box.y2,
                        "image_width": frame_result.image_width,
                        "image_height": frame_result.image_height,
                    }
                )
        return rows


__all__ = ["PredictionExporter"]
