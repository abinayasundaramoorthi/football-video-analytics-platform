"""Pitch calibration / homography domain module.

This package will contain the logic that maps pixel-space player and ball
positions onto real-world pitch coordinates (meters), using keypoint-based
or manual four-point calibration and OpenCV's perspective transform.

Not implemented in this phase by design. Related configuration lives in
``configs/base.yaml`` under the ``homography`` key and is exposed via
``src.config.settings.HomographySettings``.
"""
