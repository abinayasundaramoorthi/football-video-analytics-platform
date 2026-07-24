"""Abstract interface (port) for tactical formation detection engines.

A concrete clustering-based implementation will be provided under
``src/formation`` in a later phase.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List

from src.schemas.formation import Formation
from src.schemas.player import Player
from src.utils.constants import TeamSide


class FormationDetector(ABC):
    """Contract for any tactical-formation detection engine.

    Implementations infer a team's shape (e.g. lines of defenders,
    midfielders, attackers, and an overall formation label such as
    ``"4-3-3"``) from the current positions of its players.
    """

    @abstractmethod
    def detect(self, players: List[Player], team: TeamSide, frame_index: int) -> Formation:
        """Infer the tactical formation for one team at one frame.

        Args:
            players: Players belonging to ``team`` at ``frame_index``, with
                pitch-space positions already computed.
            team: Which team this formation is being computed for.
            frame_index: Frame at which the formation snapshot is taken.

        Returns:
            The inferred :class:`~src.schemas.formation.Formation`.

        Raises:
            FormationDetectionError: If formation inference fails. (Mapped
                to the platform's shared exception hierarchy in the
                implementation module.)
        """
        raise NotImplementedError


__all__ = ["FormationDetector"]
