"""Abstract interfaces (ports) defining the domain's contracts.

Every class in this package is an :class:`abc.ABC` with no implementation.
Concrete adapters (YOLO detector, ByteTrack tracker, mplsoccer visualizer,
...) live in their own top-level modules (``src/detection``,
``src/tracking``, ``src/visualization``, ...) and will be added in later
phases of the project. Depending on these interfaces (rather than concrete
classes) throughout ``src/services`` keeps the domain layer swappable and
testable (Dependency Inversion Principle).
"""

from src.core.interfaces.analytics_engine import AnalyticsEngine
from src.core.interfaces.detector import Detector
from src.core.interfaces.formation_detector import FormationDetector
from src.core.interfaces.report_generator import ReportGenerator
from src.core.interfaces.tracker import Tracker
from src.core.interfaces.video_processor import VideoProcessor
from src.core.interfaces.visualizer import Visualizer

__all__ = [
    "AnalyticsEngine",
    "Detector",
    "FormationDetector",
    "ReportGenerator",
    "Tracker",
    "VideoProcessor",
    "Visualizer",
]
