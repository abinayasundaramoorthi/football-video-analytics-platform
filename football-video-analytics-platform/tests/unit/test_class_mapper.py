"""Unit tests for src.detection.class_mapper."""

from __future__ import annotations

import pytest

from src.detection.class_mapper import ClassMapper

pytestmark = pytest.mark.unit


class TestClassMapper:
    """Tests for src.detection.class_mapper.ClassMapper."""

    def test_maps_canonical_names_directly(self) -> None:
        mapper = ClassMapper()

        assert mapper.map("player") == "player"
        assert mapper.map("goalkeeper") == "goalkeeper"
        assert mapper.map("referee") == "referee"
        assert mapper.map("ball") == "ball"

    def test_maps_common_aliases(self) -> None:
        mapper = ClassMapper()

        assert mapper.map("person") == "player"
        assert mapper.map("GK") == "goalkeeper"
        assert mapper.map("ref") == "referee"
        assert mapper.map("sports ball") == "ball"

    def test_is_case_insensitive(self) -> None:
        mapper = ClassMapper()

        assert mapper.map("PLAYER") == "player"
        assert mapper.map("Player") == "player"

    def test_unrecognized_class_falls_back_to_unknown(self) -> None:
        mapper = ClassMapper()

        assert mapper.map("skateboard") == "unknown"

    def test_explicit_class_mapping_takes_precedence(self) -> None:
        mapper = ClassMapper(class_mapping={"0": "player", "1": "ball"})

        assert mapper.map("0") == "player"
        assert mapper.map("1") == "ball"

    def test_explicit_mapping_to_invalid_target_falls_back_to_unknown(self) -> None:
        mapper = ClassMapper(class_mapping={"weird_class": "not_a_real_class"})

        assert mapper.map("weird_class") == "unknown"
