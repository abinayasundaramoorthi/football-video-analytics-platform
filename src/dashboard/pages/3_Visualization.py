"""Visualization page - explore analytics results visually.

Charting (mplsoccer pitch maps, Plotly interactive charts) will be wired in
once ``src.visualization`` and ``src.analytics`` are implemented. This phase
establishes the page layout and the empty/loading states.
"""

from __future__ import annotations

import streamlit as st

from src.config import get_settings
from src.dashboard.components.common import empty_state, page_header
from src.dashboard.components.sidebar import render_sidebar
from src.dashboard.styles.theme import inject_theme

settings = get_settings()
st.set_page_config(
    page_title=f"Visualization · {settings.dashboard.title}",
    page_icon=settings.dashboard.page_icon,
    layout=settings.dashboard.layout,
)
inject_theme(settings.dashboard.theme)
render_sidebar(settings, active_page="Visualization")

page_header("Visualization", "Explore tracking, formation, and match analytics visually.")

tab_pitch, tab_heatmap, tab_stats = st.tabs(["Pitch View", "Heatmaps", "Statistics"])

with tab_pitch:
    empty_state("Run an analysis to view player and ball trajectories on the pitch.")

with tab_heatmap:
    empty_state("Run an analysis to view team/player occupancy heatmaps.")

with tab_stats:
    empty_state("Run an analysis to view possession, speed, and distance statistics.")
