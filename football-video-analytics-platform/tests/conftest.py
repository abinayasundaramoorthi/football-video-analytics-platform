"""Shared Pytest fixtures and test-session bootstrap.

Setting ``ENVIRONMENT``/``CONFIG_DIR`` here, before any ``src`` module is
imported, guarantees every test run loads ``configs/testing.yaml``
regardless of the developer's shell environment or IDE test runner
configuration.
"""

from __future__ import annotations

import os

os.environ.setdefault("ENVIRONMENT", "testing")
os.environ.setdefault("CONFIG_DIR", "configs")

import numpy as np
import pytest

from src.config import get_settings
from src.config.settings import Settings
from src.core.interfaces.detector import Detector
from src.schemas.detection import BoundingBox, Detection


@pytest.fixture(scope="session", autouse=True)
def _clear_settings_cache_once() -> None:
    """Ensure settings are (re)built fresh for the test session."""
    get_settings.cache_clear()


@pytest.fixture()
def settings() -> Settings:
    """Provide the validated, testing-environment application settings."""
    return get_settings()


class MockDetector(Detector):
    """A deterministic, in-memory stand-in for a real detector, for tests.

    Never touches disk, GPU, or the network - it simply returns whatever
    detections it was constructed with, while recording how many times it
    was called so tests can assert on call counts.
    """

    def __init__(self, detections: list[Detection] | None = None) -> None:
        self.detections = detections if detections is not None else []
        self.load_call_count = 0
        self.detect_call_count = 0
        self.detect_batch_call_count = 0
        self._loaded = False

    def load(self) -> None:
        self.load_call_count += 1
        self._loaded = True

    def detect(self, frame: np.ndarray) -> list[Detection]:
        self.detect_call_count += 1
        return list(self.detections)

    def detect_batch(self, frames: list[np.ndarray]) -> list[list[Detection]]:
        self.detect_batch_call_count += 1
        return [list(self.detections) for _ in frames]


@pytest.fixture()
def sample_bounding_box() -> BoundingBox:
    """A simple, valid bounding box for use across tests."""
    return BoundingBox(x1=10.0, y1=10.0, x2=60.0, y2=110.0)


@pytest.fixture()
def sample_detections(sample_bounding_box: BoundingBox) -> list[Detection]:
    """A small, representative list of detections spanning every class."""
    return [
        Detection(
            detection_id=0,
            class_id=0,
            class_name="player",
            confidence=0.91,
            bounding_box=sample_bounding_box,
        ),
        Detection(
            detection_id=1,
            class_id=1,
            class_name="goalkeeper",
            confidence=0.85,
            bounding_box=BoundingBox(x1=200.0, y1=50.0, x2=240.0, y2=140.0),
        ),
        Detection(
            detection_id=2,
            class_id=3,
            class_name="ball",
            confidence=0.77,
            bounding_box=BoundingBox(x1=300.0, y1=300.0, x2=312.0, y2=312.0),
        ),
    ]


@pytest.fixture()
def mock_detector(sample_detections: list[Detection]) -> MockDetector:
    """A :class:`MockDetector` pre-loaded with :func:`sample_detections`."""
    return MockDetector(detections=sample_detections)
