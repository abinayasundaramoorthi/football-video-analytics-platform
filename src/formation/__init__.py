"""Tactical formation detection domain module.

This package will contain a concrete implementation of
:class:`src.core.interfaces.formation_detector.FormationDetector`, using
clustering (KMeans/DBSCAN) over pitch-space player positions to infer
tactical lines and formation labels (e.g. "4-3-3", "4-4-2").

Not implemented in this phase by design - only the abstract contract in
``src.core.interfaces.formation_detector`` exists so far.
"""
