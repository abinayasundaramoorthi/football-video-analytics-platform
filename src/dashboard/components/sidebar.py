"""Shared sidebar navigation component for the Streamlit dashboard.

Every page calls :func:`render_sidebar` so navigation, branding, and
environment/version info stay perfectly consistent across the app without
duplicating markup in each page module.
"""

from __future__ import annotations

import streamlit as st

from src.config import Settings


def render_sidebar(settings: Settings, active_page: str) -> None:
    """Render the shared sidebar: branding, navigation, and status info.

    Args:
        settings: Application settings (used for project name/version and
            active environment/feature flags).
        active_page: Name of the currently active page, used to visually
            highlight the corresponding navigation entry.
    """
    with st.sidebar:
        st.markdown(f"### ⚽ {settings.project.name}")
        st.caption(f"v{settings.project.version} · {settings.environment}")

        st.divider()

        pages = {
            "Home": "app.py",
            "Upload": "pages/1_Upload.py",
            "Analysis": "pages/2_Analysis.py",
            "Visualization": "pages/3_Visualization.py",
            "Settings": "pages/4_Settings.py",
            "About": "pages/5_About.py",
        }

        st.markdown("#### Navigation")
        for page_name in pages:
            marker = "🟢" if page_name == active_page else "⚪"
            if page_name == active_page:
                label = f"{marker} **{page_name}**"
            else:
                label = f"{marker} {page_name}"
            st.markdown(label)

        st.divider()

        st.markdown("#### Status")
        gpu_label = "GPU" if settings.feature_flags.enable_gpu else "CPU"
        st.markdown(
            f'<span class="ftip-pill">{gpu_label}</span> '
            f'<span class="ftip-pill">{settings.detection.device}</span>',
            unsafe_allow_html=True,
        )

        st.caption("Built with FastAPI · Streamlit · Ultralytics · ByteTrack")


__all__ = ["render_sidebar"]
