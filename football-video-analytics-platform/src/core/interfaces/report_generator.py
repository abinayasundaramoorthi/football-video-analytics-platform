"""Abstract interface (port) for match report generation.

A concrete implementation (PDF/HTML export of analytics + visualizations)
will be provided under ``src/services`` in a later phase.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from src.schemas.analytics import MatchAnalytics
from src.schemas.match import Match


class ReportGenerator(ABC):
    """Contract for generating a shareable report from match analytics."""

    @abstractmethod
    def generate(self, match: Match, analytics: MatchAnalytics, output_dir: Path) -> Path:
        """Generate a report artifact summarizing a match's analytics.

        Args:
            match: The match being reported on.
            analytics: Computed analytics for the match.
            output_dir: Directory the report artifact should be written to.

        Returns:
            Path to the generated report file.

        Raises:
            ReportGenerationError: If report generation fails.
        """
        raise NotImplementedError


__all__ = ["ReportGenerator"]
