"""Object detection domain module.

This package will contain concrete implementations of
:class:`src.core.interfaces.detector.Detector`, starting with an
Ultralytics YOLO-backed detector (player/goalkeeper/referee/ball classes)
and a Supervision-based post-processing layer (NMS, class filtering).

Not implemented in this phase by design - only the abstract contract in
``src.core.interfaces.detector`` exists so far. Implementation lands in the
computer-vision phase of the project.
"""
