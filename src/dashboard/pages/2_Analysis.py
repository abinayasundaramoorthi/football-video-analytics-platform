"""Analysis page - configure and (in a later phase) run the analytics pipeline.

This phase renders the full configuration UX (thresholds, algorithms) bound
to live application settings, so it is immediately useful for verifying
configuration and will drive real pipeline runs once
``src.services`` orchestration is implemented.
"""

from __future__ import annotations

import streamlit as st

from src.config import get_settings
from src.dashboard.components.common import empty_state, page_header
from src.dashboard.components.sidebar import render_sidebar
from src.dashboard.styles.theme import inject_theme

settings = get_settings()
st.set_page_config(
    page_title=f"Analysis · {settings.dashboard.title}",
    page_icon=settings.dashboard.page_icon,
    layout=settings.dashboard.layout,
)
inject_theme(settings.dashboard.theme)
render_sidebar(settings, active_page="Analysis")

page_header("Run Analysis", "Configure pipeline parameters for the selected video.")

with st.form("analysis_configuration_form"):
    st.markdown("#### Detection")
    confidence_threshold = st.slider(
        "Confidence threshold",
        min_value=0.0,
        max_value=1.0,
        value=settings.detection.confidence_threshold,
        step=0.05,
    )
    iou_threshold = st.slider(
        "IoU threshold",
        min_value=0.0,
        max_value=1.0,
        value=settings.detection.iou_threshold,
        step=0.05,
    )

    st.markdown("#### Tracking")
    tracking_algorithm = st.selectbox(
        "Algorithm",
        options=["bytetrack"],
        index=0,
        disabled=True,
        help="Additional tracking algorithms may be added in a later phase.",
    )

    st.markdown("#### Formation")
    clustering_method = st.selectbox(
        "Clustering method",
        options=["kmeans", "dbscan"],
        index=0 if settings.formation.clustering_method == "kmeans" else 1,
    )

    submitted = st.form_submit_button("Run Analysis", type="primary")

if submitted:
    st.warning(
        "The detection/tracking/analytics pipeline is not implemented in "
        "this foundational phase. Your configuration has been validated "
        "and captured for when pipeline execution is enabled."
    )
    st.json(
        {
            "confidence_threshold": confidence_threshold,
            "iou_threshold": iou_threshold,
            "tracking_algorithm": tracking_algorithm,
            "clustering_method": clustering_method,
        }
    )
else:
    empty_state("Configure parameters above and click 'Run Analysis'.")
