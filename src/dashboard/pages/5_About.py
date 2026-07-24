"""About page - project background, architecture, and roadmap summary."""

from __future__ import annotations

import streamlit as st

from src.config import get_settings
from src.dashboard.components.common import page_header
from src.dashboard.components.sidebar import render_sidebar
from src.dashboard.styles.theme import inject_theme

settings = get_settings()
st.set_page_config(
    page_title=f"About · {settings.dashboard.title}",
    page_icon=settings.dashboard.page_icon,
    layout=settings.dashboard.layout,
)
inject_theme(settings.dashboard.theme)
render_sidebar(settings, active_page="About")

page_header("About", settings.project.description)

st.markdown(
    """
The **Football Tactical Intelligence Platform** is an AI-powered system for
extracting tactical insight from raw football match footage: player and
ball detection, multi-object tracking, pitch calibration, formation
inference, and match analytics.

This release establishes the platform's **production foundation**:
configuration management, logging, exception handling, the FastAPI service
layer, the Streamlit dashboard shell, data schemas, and abstract domain
interfaces. Computer-vision algorithms are layered on top of this
foundation in subsequent phases.
"""
)

st.markdown("#### Architecture Layers")
st.markdown(
    """
1. **Configuration** — YAML + environment variables, validated with Pydantic Settings.
2. **Core interfaces** — abstract contracts for detection, tracking, formation, analytics.
3. **Schemas** — typed, validated data models shared across every layer.
4. **Services** — orchestration of domain modules into complete use cases.
5. **Presentation** — FastAPI (REST) and Streamlit (dashboard), both thin.
"""
)

st.divider()
st.caption(f"{settings.project.name} · v{settings.project.version}")
