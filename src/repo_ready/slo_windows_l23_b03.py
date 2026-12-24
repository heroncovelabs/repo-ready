"""Deterministic sliding time-window aggregation for SLO evaluation.

Pure standard library.  A :class:`SlidingWindowAggregator` stores request
samples (timestamp, latency, error flag) sorted by timestamp, so samples may
arrive out of order.  :meth:`SlidingWindowAggregator.stats` summarises the
samples in the half-open interval ``(now - window, now]`` for any of the
configured windows (by default :data:`DEFAULT_WINDOWS`: ``5m``, ``1h`` and
``6h``).

Percentiles use the exact nearest-rank method (:func:`nearest_rank`) and burn
rates (:func:`burn_rate`) are computed with exact rational arithmetic, so the
same samples always produce bit-identical results.  A window without traffic
reports zero requests, a burn rate of ``0.0`` and ``None`` percentiles rather
than dividing by zero.
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from fractions import Fraction
from typing import Any

__all__ = [
    "DEFAULT_WINDOWS",
    "PERCENTILES",
    "SlidingWindowAggregator",
    "WindowStats",
    "burn_rate",
    "nearest_rank",
]

#: Window name to length in seconds, shortest first.
DEFAULT_WINDOWS: Mapping[str, int] = {"5m": 300, "1h": 3600, "6h": 21600}

#: Latency percentiles reported for every window.
PERCENTILES: tuple[int, ...] = (50, 95, 99)


def nearest_rank(sorted_values: Sequence[float], percentile: float) -> float | None:
    """Return the nearest-rank ``percentile`` of ascending ``sorted_values``.

    The result is the value at rank ``ceil(percentile / 100 * n)`` (1-based),
    so it is always an observed sample.  An empty sequence yields ``None``.
    """
    if not 0 < percentile <= 100:
        raise ValueError(f"percentile must be in (0, 100], got {percentile!r}")
    if not sorted_values:
        return None
    rank = math.ceil(Fraction(str(percentile)) * len(sorted_values) / 100)
    return sorted_values[max(rank, 1) - 1]


def burn_rate(errors: int, total: int, slo_target: float) -> float:
    """Return how fast the error budget of ``slo_target`` is being consumed.

    A burn rate of ``1.0`` spends exactly the budget over the SLO period.  Zero
    traffic burns nothing and returns ``0.0``.
    """
    if not 0 < slo_target < 1:
        raise ValueError(f"slo_target must be in (0, 1), got {slo_target!r}")
    if total == 0:
        return 0.0
    budget = 1 - Fraction(str(slo_target))
    return float(Fraction(errors, total) / budget)


@dataclass(frozen=True)
class WindowStats:
    """Aggregated request metrics for one window ending at ``end``."""

    window: str
    window_s: int
    end: float
    total: int
    errors: int
    error_rate: float
    burn_rate: float
    p50: float | None
    p95: float | None
    p99: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SlidingWindowAggregator:
    """Time-ordered sample store answering per-window SLO questions.

    Samples older than the longest window, measured from the newest timestamp
    added, can never fall inside a future window and are evicted on insert.
    """

    def __init__(self, windows: Mapping[str, int] = DEFAULT_WINDOWS) -> None:
        if not windows:
            raise ValueError("at least one window is required")
        for name, length in windows.items():
            if length <= 0:
                raise ValueError(f"window {name!r} must be positive, got {length!r}")
        self.windows: dict[str, int] = dict(windows)
        self._horizon_s = max(self.windows.values())
        # (timestamp, insertion sequence, latency_ms, is_error); the sequence
        # keeps equal timestamps in arrival order.
        self._samples: list[tuple[float, int, float, bool]] = []
        self._sequence = 0
        self._newest: float | None = None

    def __len__(self) -> int:
        return len(self._samples)

    def add(self, timestamp: float, latency_ms: float, is_error: bool) -> None:
        """Insert one sample, keeping the store sorted by timestamp."""
        bisect.insort(self._samples, (timestamp, self._sequence, latency_ms, is_error))
        self._sequence += 1
        if self._newest is None or timestamp > self._newest:
            self._newest = timestamp
        cutoff = bisect.bisect_right(
            self._samples, self._newest - self._horizon_s, key=lambda sample: sample[0]
        )
        del self._samples[:cutoff]

    def stats(self, window: str, now: float, slo_target: float) -> WindowStats:
        """Summarise samples with ``now - window < timestamp <= now``."""
        if window not in self.windows:
            raise KeyError(f"unknown window {window!r}")
        length = self.windows[window]
        lo = bisect.bisect_right(self._samples, now - length, key=lambda sample: sample[0])
        hi = bisect.bisect_right(self._samples, now, key=lambda sample: sample[0])
        selected = self._samples[lo:hi]
        total = len(selected)
        errors = sum(1 for sample in selected if sample[3])
        latencies = sorted(sample[2] for sample in selected)
        p50, p95, p99 = (nearest_rank(latencies, pct) for pct in PERCENTILES)
        return WindowStats(
            window=window,
            window_s=length,
            end=now,
            total=total,
            errors=errors,
            error_rate=errors / total if total else 0.0,
            burn_rate=burn_rate(errors, total, slo_target),
            p50=p50,
            p95=p95,
            p99=p99,
        )

    def snapshot(self, now: float, slo_target: float) -> dict[str, WindowStats]:
        """Return :meth:`stats` for every configured window, shortest first."""
        ordered = sorted(self.windows, key=lambda name: (self.windows[name], name))
        return {name: self.stats(name, now, slo_target) for name in ordered}
