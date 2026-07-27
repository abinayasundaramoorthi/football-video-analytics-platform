"""Upload page - the interactive detection workbench.

Lets users upload a video or image, run the Phase 2 YOLO detection engine
against it, watch progress, and review/download the annotated output,
per-frame results, and aggregate statistics. All processing goes through
the same :mod:`src.services` layer the API uses, so behavior here is always
consistent with ``POST /detect/video`` and ``POST /detect/image``.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import streamlit as st

from src.config import get_settings
from src.dashboard.components.common import empty_state, metric_row, page_header
from src.dashboard.components.sidebar import render_sidebar
from src.dashboard.styles.theme import inject_theme
from src.exceptions import FootballTacticalIntelligenceError
from src.services import get_detection_services
from src.utils.helpers import safe_filename, timestamp_slug
from src.utils.logger import get_logger

logger = get_logger(__name__)

settings = get_settings()
st.set_page_config(
    page_title=f"Upload · {settings.dashboard.title}",
    page_icon=settings.dashboard.page_icon,
    layout=settings.dashboard.layout,
)
inject_theme(settings.dashboard.theme)
render_sidebar(settings, active_page="Upload")

page_header(
    "Detection Workbench",
    "Upload match footage or a single frame and run the YOLO detection engine.",
)

services = get_detection_services()

media_type = st.radio("Media type", options=["Video", "Image"], horizontal=True)

if media_type == "Video":
    uploaded_file = st.file_uploader(
        "Select a video file",
        type=[ext.lstrip(".") for ext in settings.video.supported_formats],
        accept_multiple_files=False,
        help=f"Supported formats: {', '.join(settings.video.supported_formats)}",
    )
else:
    uploaded_file = st.file_uploader(
        "Select an image file",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        accept_multiple_files=False,
    )

if uploaded_file is None:
    empty_state("No file uploaded yet. Choose a file above to get started.")
    st.stop()

st.markdown(
    '<div class="ftip-card">'
    f"<strong>Filename:</strong> {uploaded_file.name}<br/>"
    f"<strong>Size:</strong> {round(uploaded_file.size / (1024 * 1024), 2)} MB"
    "</div>",
    unsafe_allow_html=True,
)

with st.expander("Detection settings", expanded=False):
    st.write(
        {
            "model_variant": settings.detection.model_variant,
            "device": settings.detection.device,
            "confidence_threshold": settings.detection.confidence_threshold,
            "iou_threshold": settings.detection.iou_threshold,
            "classes": settings.detection.classes,
        }
    )
    st.caption("Change these in `configs/*.yaml` or via `FTIP_DETECTION__*` env vars.")

run_clicked = st.button("Run Detection", type="primary")

if not run_clicked:
    empty_state("Click 'Run Detection' to process this file.")
    st.stop()

upload_dir = Path(tempfile.gettempdir()) / "ftip_uploads"
upload_dir.mkdir(parents=True, exist_ok=True)
suffix = Path(uploaded_file.name).suffix
local_path = upload_dir / safe_filename(f"upload_{timestamp_slug()}{suffix}")
local_path.write_bytes(uploaded_file.getvalue())

try:
    if media_type == "Video":
        progress_bar = st.progress(0.0, text="Starting detection...")

        def _on_progress(frames_done: int, total_frames: int) -> None:
            fraction = min(frames_done / total_frames, 1.0) if total_frames else 0.0
            progress_bar.progress(fraction, text=f"Processed {frames_done}/{total_frames} frames")

        with st.spinner("Running detection over video..."):
            result = services.video_service.process_video(
                local_path, progress_callback=_on_progress
            )
        progress_bar.progress(1.0, text="Detection complete")
        summary = services.statistics.summarize_video(result)

        st.success(
            f"Processed {result.total_frames} frames in "
            f"{result.processing_time_seconds:.1f}s "
            f"({result.processing_fps:.1f} fps throughput)."
        )

        st.markdown("#### Summary")
        metric_row(
            [
                ("Total detections", str(summary.total_detections)),
                ("Avg. detections/frame", f"{summary.average_detections_per_frame:.1f}"),
                ("Avg. confidence", f"{summary.average_confidence:.2f}"),
                ("Avg. inference time", f"{summary.average_inference_time_ms:.1f} ms"),
            ]
        )

        if summary.detections_per_class:
            st.markdown("#### Detections by class")
            st.bar_chart(summary.detections_per_class)

        if result.annotated_video_path and result.annotated_video_path.is_file():
            st.markdown("#### Annotated Video")
            st.video(str(result.annotated_video_path))
            with result.annotated_video_path.open("rb") as video_file:
                st.download_button(
                    "Download annotated video",
                    data=video_file.read(),
                    file_name=result.annotated_video_path.name,
                    mime="video/mp4",
                )

        st.markdown("#### Export Results")
        export_columns = st.columns(2)
        with export_columns[0]:
            if st.button("Export JSON"):
                json_path = services.exporter.to_json(
                    result, settings.output.resolved("json_dir")
                )
                st.success(f"Saved to {json_path}")
        with export_columns[1]:
            if st.button("Export CSV"):
                csv_path = services.exporter.to_csv(
                    result, settings.output.resolved("csv_dir")
                )
                st.success(f"Saved to {csv_path}")

    else:
        with st.spinner("Running detection over image..."):
            frame_result = services.image_service.process_image(local_path)
        summary = services.statistics.summarize([frame_result])

        st.success(f"Detected {frame_result.detection_count} object(s).")

        st.markdown("#### Summary")
        metric_row(
            [
                ("Total detections", str(summary.total_detections)),
                ("Avg. confidence", f"{summary.average_confidence:.2f}"),
                ("Inference time", f"{frame_result.inference_time_ms:.1f} ms"),
            ]
        )

        if summary.detections_per_class:
            st.markdown("#### Detections by class")
            st.bar_chart(summary.detections_per_class)

        annotated_image_dir = settings.output.resolved("annotated_image_dir")
        if annotated_image_dir.is_dir():
            candidates = sorted(
                annotated_image_dir.glob(f"{local_path.stem}*"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if candidates:
                st.markdown("#### Annotated Image")
                st.image(str(candidates[0]))
                with candidates[0].open("rb") as image_file:
                    st.download_button(
                        "Download annotated image",
                        data=image_file.read(),
                        file_name=candidates[0].name,
                        mime="image/jpeg",
                    )

        st.markdown("#### Raw Detections")
        st.json(frame_result.model_dump(mode="json"))

    logger.info("Dashboard detection run completed | file={name}", name=uploaded_file.name)

except FootballTacticalIntelligenceError as exc:
    st.error(f"Detection failed: {exc.message}")
    logger.warning("Dashboard detection run failed | error={error}", error=exc.message)
