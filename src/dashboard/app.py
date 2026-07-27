"""Streamlit dashboard entry point - the Home page.

Run with::

    streamlit run src/dashboard/app.py

Streamlit's multipage convention is used: additional pages live in the
sibling ``pages/`` directory and are auto-discovered and listed in the
sidebar/page-selector by Streamlit itself. Our own :func:`render_sidebar`
component supplements that with project branding and status info.
"""

from __future__ import annotations

import streamlit as st

from src.config import get_settings
from src.dashboard.components.common import metric_row, page_header
from src.dashboard.components.sidebar import render_sidebar
from src.dashboard.styles.theme import inject_theme
from src.utils.logger import get_logger

logger = get_logger(__name__)


def configure_page(settings) -> None:
    """Apply Streamlit page-level configuration (must run once, first)."""
    st.set_page_config(
        page_title=settings.dashboard.title,
        page_icon=settings.dashboard.page_icon,
        layout=settings.dashboard.layout,
        initial_sidebar_state=settings.dashboard.initial_sidebar_state,
    )


def render_home_page() -> None:
    """Render the Home page content."""
    settings = get_settings()

    configure_page(settings)
    inject_theme(settings.dashboard.theme)
    render_sidebar(settings, active_page="Home")

    page_header(
        settings.dashboard.title,
        "AI-powered tactical analysis for football match footage.",
    )

    st.markdown(
        "Welcome. This platform ingests match footage and produces "
        "detection, tracking, formation, and analytics insights. This "
        "foundational release establishes the production architecture; "
        "computer-vision capabilities are enabled in subsequent phases."
    )

    metric_row(
        [
            ("Environment", settings.environment.capitalize()),
            ("Detection Device", settings.detection.device.upper()),
            ("Tracking Algorithm", settings.tracking.algorithm),
        ]
    )

    st.divider()

    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown("### Get Started")
        st.markdown(
            "1. Open **Upload** and add a match video.\n"
            "2. Open **Analysis** to configure and run a pipeline.\n"
            "3. Open **Visualization** to explore results.\n"
        )

    with col_right:
        st.markdown("### Platform Modules")
        st.markdown(
            "- Detection (Ultralytics YOLO)\n"
            "- Tracking (ByteTrack)\n"
            "- Homography (pitch calibration)\n"
            "- Formation detection\n"
            "- Match analytics\n"
            "- Visualization (mplsoccer / Plotly)\n"
        )

    logger.debug("Rendered Home page")


render_home_page()
