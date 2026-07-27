"""Reusable Streamlit UI components shared across dashboard pages."""

from __future__ import annotations

from typing import Sequence

import streamlit as st


def page_header(title: str, subtitle: str | None = None) -> None:
    """Render a consistent page header.

    Args:
        title: Main page title.
        subtitle: Optional descriptive subtitle shown beneath the title.
    """
    st.markdown(f"## {title}")
    if subtitle:
        st.caption(subtitle)
    st.divider()


def metric_card(label: str, value: str, delta: str | None = None) -> None:
    """Render a single metric inside a styled card.

    Args:
        label: Metric label (e.g. ``"Avg. Possession"``).
        value: Metric value to display (e.g. ``"54%"``).
        delta: Optional delta/trend string passed through to ``st.metric``.
    """
    with st.container():
        st.markdown('<div class="ftip-card">', unsafe_allow_html=True)
        st.metric(label=label, value=value, delta=delta)
        st.markdown("</div>", unsafe_allow_html=True)


def metric_row(metrics: Sequence[tuple[str, str]]) -> None:
    """Render a horizontal row of metric cards.

    Args:
        metrics: Sequence of ``(label, value)`` tuples, one per column.
    """
    columns = st.columns(len(metrics))
    for column, (label, value) in zip(columns, metrics):
        with column:
            metric_card(label, value)


def empty_state(message: str, icon: str = "ℹ️") -> None:
    """Render a consistent placeholder for pages/sections with no data yet.

    Args:
        message: Message explaining what the user should do next.
        icon: Emoji/icon prefix.
    """
    st.info(f"{icon} {message}")


__all__ = ["page_header", "metric_card", "metric_row", "empty_state"]
