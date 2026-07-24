"""Shared Streamlit styling helpers.

Centralizes CSS injection so every page renders consistently, and keeps
color/spacing decisions in one place instead of scattered `st.markdown`
calls with inline styles across pages.
"""

from __future__ import annotations

import streamlit as st

_DARK_THEME_CSS = """
<style>
    :root {
        --ftip-bg: #0e1117;
        --ftip-surface: #161b22;
        --ftip-border: #262d3a;
        --ftip-accent: #2dd36f;
        --ftip-text-muted: #9aa4b2;
    }

    .ftip-card {
        background-color: var(--ftip-surface);
        border: 1px solid var(--ftip-border);
        border-radius: 0.75rem;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1rem;
    }

    .ftip-metric-label {
        color: var(--ftip-text-muted);
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }

    .ftip-pill {
        display: inline-block;
        padding: 0.15rem 0.65rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        background-color: rgba(45, 211, 111, 0.15);
        color: var(--ftip-accent);
        border: 1px solid rgba(45, 211, 111, 0.35);
    }

    section[data-testid="stSidebar"] {
        border-right: 1px solid var(--ftip-border);
    }
</style>
"""

_LIGHT_THEME_CSS = """
<style>
    .ftip-card {
        background-color: #f6f8fa;
        border: 1px solid #d0d7de;
        border-radius: 0.75rem;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1rem;
    }

    .ftip-metric-label {
        color: #57606a;
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }

    .ftip-pill {
        display: inline-block;
        padding: 0.15rem 0.65rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        background-color: rgba(26, 127, 55, 0.1);
        color: #1a7f37;
        border: 1px solid rgba(26, 127, 55, 0.3);
    }
</style>
"""


def inject_theme(theme: str) -> None:
    """Inject the dashboard's custom CSS for the given theme.

    Args:
        theme: Either ``"dark"`` or ``"light"``. Any other value falls back
            to the dark theme, since the dashboard is dark-mode-first.
    """
    css = _LIGHT_THEME_CSS if theme == "light" else _DARK_THEME_CSS
    st.markdown(css, unsafe_allow_html=True)


__all__ = ["inject_theme"]
