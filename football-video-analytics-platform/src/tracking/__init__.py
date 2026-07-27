"""Multi-object tracking domain module.

This package will contain a concrete implementation of
:class:`src.core.interfaces.tracker.Tracker` backed by ByteTrack, consuming
per-frame detections from ``src.detection`` and producing stable track IDs
for players, goalkeepers, referees, and the ball.

Not implemented in this phase by design - only the abstract contract in
``src.core.interfaces.tracker`` exists so far.
"""
