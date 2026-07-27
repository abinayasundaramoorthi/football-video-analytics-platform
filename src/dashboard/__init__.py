"""Streamlit presentation layer.

``app.py`` is the multipage entry point (Home page); ``pages/`` contains the
remaining pages using Streamlit's native multipage convention;
``components/`` holds shared UI building blocks; ``styles/`` holds theme
CSS. This layer must not contain business logic - it reads from
``src.config`` and will call into ``src.services`` once implemented.
"""
