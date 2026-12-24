"""Deterministic sliding time-window aggregation for SLO latency and errors.

Pure standard library.  A :class:`WindowAggregator` keeps the samples of one
metric stream ordered by timestamp, so samples may arrive out of order.
:meth:`WindowAggregator.stats` summarizes every configured window ending at a
given instant: a window of ``d`` seconds ending at ``now`` covers samples with
``now - d < ts <= now``.

Latency percentiles use the exact nearest-rank method (the smallest value
whose rank is at least ``ceil(p / 100 * n)``) and are ``None`` for an empty
window.  The burn rate is the observed error rate divided by the error budget
``1 - slo_target``; a window without traffic has an error rate and burn rate
of ``0.0`` instead of dividing by zero.
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import NamedTuple

__all__ = [
    "DEFAULT_WINDOWS",
    "Sample",
    "WindowAggregator",
    "WindowStats",
    "burn_rate",
    "nearest_rank",
]

#: Window name to duration in seconds, shortest first.
DEFAULT_WINDOWS: Mapping[str, float] = {"5m": 300.0, "1h": 3600.0, "6h": 21600.0}


class Sample(NamedTuple):
    """One request observation."""

    ts: float
    latency_ms: float
    is_error: bool


@dataclass(frozen=True)
class WindowStats:
    """Aggregate of the samples inside one window."""

    window: str
    requests: int
    errors: int
    error_rate: float
    burn_rate: float
    p50_ms: float | None
    p95_ms: float | None
    p99_ms: float | None


def nearest_rank(sorted_values: Sequence[float], percentile: float) -> float | None:
    """Return the nearest-rank ``percentile`` of ascending ``sorted_values``."""
    if not 0 < percentile <= 100:
        raise ValueError(f"percentile must be in (0, 100], got {percentile!r}")
    if not sorted_values:
        return None
    rank = math.ceil(percentile / 100 * len(sorted_values))
    return sorted_values[max(rank, 1) - 1]


def burn_rate(errors: int, requests: int, slo_target: float) -> float:
    """Return how fast the error budget burns; ``1.0`` spends it exactly."""
    if not 0 < slo_target < 1:
        raise ValueError(f"slo_target must be in (0, 1), got {slo_target!r}")
    if requests == 0:
        return 0.0
    # Rounding absorbs the float noise of ``1 - slo_target`` (``1 - 0.999`` is
    # slightly above 0.001) so a burn rate of exactly 14.4 compares as 14.4.
    return round((errors / requests) / (1 - slo_target), 9)


class WindowAggregator:
    """Timestamp-ordered samples summarized over several sliding windows."""

    def __init__(
        self, slo_target: float, windows: Mapping[str, float] = DEFAULT_WINDOWS
    ) -> None:
        if not 0 < slo_target < 1:
            raise ValueError(f"slo_target must be in (0, 1), got {slo_target!r}")
        if not windows:
            raise ValueError("at least one window is required")
        for name, duration in windows.items():
            if not duration > 0:
                raise ValueError(f"window {name!r} must have a positive duration")
        self.slo_target = slo_target
        self.windows = dict(windows)
        self._max_duration = max(self.windows.values())
        self._samples: list[Sample] = []

    def __len__(self) -> int:
        return len(self._samples)

    def add(self, sample: Sample) -> None:
        """Insert ``sample`` in timestamp order, wherever it arrives."""
        bisect.insort(self._samples, sample)

    def evict(self, now: float) -> None:
        """Drop samples too old to fall inside any window ending at ``now``."""
        cutoff = bisect.bisect_right(self._samples, (now - self._max_duration, math.inf))
        del self._samples[:cutoff]

    def stats(self, now: float) -> list[WindowStats]:
        """Summarize each window ending at ``now``, in configuration order."""
        end = bisect.bisect_right(self._samples, (now, math.inf))
        result = []
        for name, duration in self.windows.items():
            start = bisect.bisect_right(self._samples, (now - duration, math.inf))
            in_window = self._samples[start:end]
            requests = len(in_window)
            errors = sum(1 for sample in in_window if sample.is_error)
            latencies = sorted(sample.latency_ms for sample in in_window)
            result.append(
                WindowStats(
                    window=name,
                    requests=requests,
                    errors=errors,
                    error_rate=errors / requests if requests else 0.0,
                    burn_rate=burn_rate(errors, requests, self.slo_target),
                    p50_ms=nearest_rank(latencies, 50),
                    p95_ms=nearest_rank(latencies, 95),
                    p99_ms=nearest_rank(latencies, 99),
                )
            )
        return result
