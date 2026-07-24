"""Upload page - lets users provide match footage for analysis.

This phase implements the full upload UX and file validation. Actual
processing (detection/tracking pipeline execution) is wired in a later
phase once the computer-vision modules exist.
"""

from __future__ import annotations

import streamlit as st

from src.config import get_settings
from src.dashboard.components.common import empty_state, page_header
from src.dashboard.components.sidebar import render_sidebar
from src.dashboard.styles.theme import inject_theme
from src.exceptions import ValidationError
from src.utils.logger import get_logger
from src.utils.validators import validate_video_extension
from pathlib import Path

logger = get_logger(__name__)

settings = get_settings()
st.set_page_config(
    page_title=f"Upload · {settings.dashboard.title}",
    page_icon=settings.dashboard.page_icon,
    layout=settings.dashboard.layout,
)
inject_theme(settings.dashboard.theme)
render_sidebar(settings, active_page="Upload")

page_header("Upload Match Footage", "Provide a video file to analyze.")

uploaded_file = st.file_uploader(
    "Select a video file",
    type=[ext.lstrip(".") for ext in settings.video.supported_formats],
    accept_multiple_files=False,
    help=f"Supported formats: {', '.join(settings.video.supported_formats)}",
)

if uploaded_file is None:
    empty_state("No video uploaded yet. Choose a file above to get started.")
else:
    try:
        validate_video_extension(Path(uploaded_file.name), settings.video.supported_formats)
    except ValidationError as exc:
        st.error(f"Invalid file: {exc.message}")
        logger.warning("Rejected upload: {name}", name=uploaded_file.name)
    else:
        st.success(f"'{uploaded_file.name}' looks valid and is ready to be processed.")
        st.markdown(
            '<div class="ftip-card">'
            f"<strong>Filename:</strong> {uploaded_file.name}<br/>"
            f"<strong>Size:</strong> {round(uploaded_file.size / (1024 * 1024), 2)} MB"
            "</div>",
            unsafe_allow_html=True,
        )
        st.info(
            "Video ingestion pipeline (detection → tracking → homography → "
            "formation → analytics) is enabled in a subsequent phase of "
            "this project."
        )
        logger.info("Accepted upload: {name}", name=uploaded_file.name)
