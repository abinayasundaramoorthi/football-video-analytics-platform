"""Settings page - inspect the active, validated configuration.

Reads live from :func:`src.config.get_settings`, so it always reflects the
actual environment/feature flags the dashboard process is running with -
never a hardcoded copy.
"""

from __future__ import annotations

import streamlit as st

from src.config import get_settings
from src.dashboard.components.common import page_header
from src.dashboard.components.sidebar import render_sidebar
from src.dashboard.styles.theme import inject_theme

settings = get_settings()
st.set_page_config(
    page_title=f"Settings · {settings.dashboard.title}",
    page_icon=settings.dashboard.page_icon,
    layout=settings.dashboard.layout,
)
inject_theme(settings.dashboard.theme)
render_sidebar(settings, active_page="Settings")

page_header("Settings", "Live view of the active, validated configuration.")

col_env, col_detection, col_tracking = st.columns(3)

with col_env:
    st.markdown("#### Environment")
    st.json(
        {
            "environment": settings.environment,
            "project": settings.project.name,
            "version": settings.project.version,
        }
    )

with col_detection:
    st.markdown("#### Detection")
    st.json(settings.detection.model_dump())

with col_tracking:
    st.markdown("#### Tracking")
    st.json(settings.tracking.model_dump())

st.divider()

col_homography, col_formation, col_flags = st.columns(3)

with col_homography:
    st.markdown("#### Homography")
    st.json(settings.homography.model_dump())

with col_formation:
    st.markdown("#### Formation")
    st.json(settings.formation.model_dump())

with col_flags:
    st.markdown("#### Feature Flags")
    st.json(settings.feature_flags.model_dump())

st.caption(
    "Configuration is loaded from configs/base.yaml, merged with the "
    "active environment's YAML file, and may be overridden by FTIP_-prefixed "
    "environment variables."
)
