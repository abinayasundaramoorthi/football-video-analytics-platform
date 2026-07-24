"""Unit tests for the Pydantic data schemas."""

from __future__ import annotations

import pytest
from pydantic import ValidationError as PydanticValidationError

from src.schemas.ball import Ball
from src.schemas.detection import BoundingBox, Detection
from src.schemas.player import Player
from src.utils.constants import TeamSide

pytestmark = pytest.mark.unit


class TestBoundingBox:
    """Tests for src.schemas.detection.BoundingBox."""

    def test_valid_box_computes_geometry(self) -> None:
        box = BoundingBox(x1=0, y1=0, x2=10, y2=20)

        assert box.width == 10
        assert box.height == 20
        assert box.area == 200
        assert box.center == (5.0, 10.0)

    def test_inverted_box_is_rejected(self) -> None:
        with pytest.raises(PydanticValidationError):
            BoundingBox(x1=10, y1=0, x2=0, y2=20)


class TestDetection:
    """Tests for src.schemas.detection.Detection."""

    def test_confidence_out_of_range_is_rejected(self) -> None:
        box = BoundingBox(x1=0, y1=0, x2=1, y2=1)

        with pytest.raises(PydanticValidationError):
            Detection(class_name="player", confidence=1.5, bounding_box=box)

    def test_valid_detection(self) -> None:
        box = BoundingBox(x1=0, y1=0, x2=1, y2=1)
        detection = Detection(class_name="ball", confidence=0.9, bounding_box=box)

        assert detection.class_name == "ball"
        assert detection.confidence == pytest.approx(0.9)


class TestPlayer:
    """Tests for src.schemas.player.Player."""

    def test_defaults_to_unknown_team(self) -> None:
        box = BoundingBox(x1=0, y1=0, x2=1, y2=1)
        player = Player(track_id=1, bounding_box=box)

        assert player.team == TeamSide.UNKNOWN

    def test_negative_track_id_is_rejected(self) -> None:
        box = BoundingBox(x1=0, y1=0, x2=1, y2=1)

        with pytest.raises(PydanticValidationError):
            Player(track_id=-1, bounding_box=box)


class TestBall:
    """Tests for src.schemas.ball.Ball."""

    def test_valid_ball(self) -> None:
        box = BoundingBox(x1=0, y1=0, x2=1, y2=1)
        ball = Ball(bounding_box=box, confidence=0.7)

        assert ball.possessor_track_id is None
        assert ball.confidence == pytest.approx(0.7)
