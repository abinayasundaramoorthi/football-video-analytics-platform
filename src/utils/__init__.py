"""Reusable, stateless utility modules.

Each submodule has a single, narrow responsibility:

* ``logger``      - centralized Loguru configuration.
* ``filesystem``  - path / directory helpers.
* ``video``       - video I/O metadata helpers (OpenCV).
* ``image``       - image I/O and array helpers (OpenCV/NumPy).
* ``timing``      - profiling context managers / decorators.
* ``constants``   - project-wide constants and enums.
* ``helpers``      - generic functional utilities (chunking, clamping, ...).
* ``validators``  - reusable validation functions for schemas/services.
"""
