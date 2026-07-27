"""Maps raw model class names to the platform's canonical detection classes.

Different YOLO weights label their classes differently (a generic COCO
model has no "player" class at all; a football-specific fine-tune might use
``"player"``/``"goalkeeper"``/``"referee"``/``"ball"``, or something like
``"0"``/``"1"``/``"2"``/``"3"``). This module isolates that mapping so the
rest of the detection pipeline only ever deals with the canonical
:class:`~src.utils.constants.DetectionClass` values.
"""

from __future__ import annotations

from typing import Dict

from src.utils.constants import DetectionClass
from src.utils.logger import get_logger

logger = get_logger(__name__)

#: Case-insensitive fallback aliases for common raw class name spellings,
#: used when no explicit `class_mapping` is provided in configuration.
_DEFAULT_ALIASES: Dict[str, DetectionClass] = {
    "player": DetectionClass.PLAYER,
    "players": DetectionClass.PLAYER,
    "person": DetectionClass.PLAYER,
    "goalkeeper": DetectionClass.GOALKEEPER,
    "gk": DetectionClass.GOALKEEPER,
    "keeper": DetectionClass.GOALKEEPER,
    "referee": DetectionClass.REFEREE,
    "ref": DetectionClass.REFEREE,
    "official": DetectionClass.REFEREE,
    "ball": DetectionClass.BALL,
    "sports ball": DetectionClass.BALL,
    "football": DetectionClass.BALL,
}


class ClassMapper:
    """Resolves raw model class names into canonical :class:`DetectionClass` values.

    Args:
        class_mapping: Explicit ``{raw_name: canonical_name}`` overrides
            sourced from ``configs/*.yaml`` (``detection.class_mapping``).
            Takes precedence over the built-in alias table.
    """

    def __init__(self, class_mapping: Dict[str, str] | None = None) -> None:
        self._explicit_mapping = {
            raw_name.strip().lower(): canonical_name.strip().lower()
            for raw_name, canonical_name in (class_mapping or {}).items()
        }

    def map(self, raw_class_name: str) -> str:
        """Map a raw model class name to a canonical detection class name.

        Args:
            raw_class_name: Class name as reported by the underlying model.

        Returns:
            One of the :class:`~src.utils.constants.DetectionClass` values
            (as a plain string), defaulting to ``"unknown"`` when no mapping
            is found.
        """
        normalized = raw_class_name.strip().lower()

        if normalized in self._explicit_mapping:
            mapped = self._explicit_mapping[normalized]
            valid_values = {member.value for member in DetectionClass}
            if mapped in valid_values:
                return mapped
            logger.warning(
                "Configured class_mapping target '{mapped}' is not a recognized "
                "DetectionClass; falling back to 'unknown'.",
                mapped=mapped,
            )
            return "unknown"

        if normalized in _DEFAULT_ALIASES:
            return _DEFAULT_ALIASES[normalized].value

        for member in DetectionClass:
            if member.value == normalized:
                return member.value

        return DetectionClass.UNKNOWN.value


__all__ = ["ClassMapper"]
