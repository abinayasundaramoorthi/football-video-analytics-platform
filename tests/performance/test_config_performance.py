"""Performance tests.

These tests guard against regressions in hot paths (configuration loading
today; per-frame detection/tracking throughput in later phases) by
asserting a generous upper bound on execution time - loose enough to avoid
flakiness in CI, tight enough to catch accidental O(n^2) regressions or
redundant disk I/O.
"""

from __future__ import annotations

import time

import pytest

from src.config.loader import load_yaml_config
from src.config.settings import PROJECT_ROOT

pytestmark = pytest.mark.performance


class TestConfigLoadingPerformance:
    """Performance characteristics of YAML configuration loading."""

    def test_loading_config_repeatedly_is_fast(self) -> None:
        iterations = 100
        config_dir = PROJECT_ROOT / "configs"

        start = time.perf_counter()
        for _ in range(iterations):
            load_yaml_config(config_dir, "testing")
        elapsed = time.perf_counter() - start

        average_per_call = elapsed / iterations
        assert average_per_call < 0.05, (
            f"Average config load time {average_per_call:.4f}s exceeded 0.05s budget"
        )
