"""Deterministic sliding time-window aggregation for SLO tracking.

Pure standard library.  A :class:`MultiWindowAggregator` accepts request
observations ``(timestamp, latency_ms, is_error)`` that may arrive out of
order, and answers per-window questions for the windows in :data:`WINDOWS`
(``5m``, ``1h`` and ``6h`` by default):

- request and error counts;
- exact nearest-rank ``p50``/``p95``/``p99`` latency
  (:func:`nearest_rank_percentile`);
- the error-budget burn rate (:func:`burn_rate`).

Out-of-order handling: the aggregator keeps a *watermark*, the largest
timestamp seen so far.  An observation older than ``watermark -
lateness_s`` is rejected and counted in :attr:`MultiWindowAggregator.late_dropped`;
anything newer is inserted in timestamp order, so the result does not depend
on arrival order inside the lateness horizon.

A window covers the half-open interval ``(now - size, now]``.  A window with
no traffic reports zero counts, ``None`` percentiles and a burn rate of
``0.0``; no division by zero is ever performed.
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass

WINDOWS: dict[str, int] = {"5m": 300, "1h": 3600, "6h": 21600}
"""Default window names mapped to their size in seconds, shortest first."""

PERCENTILES: tuple[int, ...] = (50, 95, 99)

DEFAULT_SLO_TARGET = 0.999
DEFAULT_LATENESS_S = 60.0


def nearest_rank_percentile(values: Iterable[float], percentile: float) -> float | None:
    """Return the exact nearest-rank ``percentile`` of ``values``.

    The nearest-rank method sorts the values and picks the element at
    1-based rank ``ceil(p / 100 * n)`` (at least 1).  An empty input yields
    ``None``.  ``percentile`` must lie in ``(0, 100]``.
    """
    if isinstance(percentile, bool) or not isinstance(percentile, (int, float)):
        raise TypeError("percentile must be a number")
    if not 0 < percentile <= 100:
        raise ValueError("percentile must be in (0, 100]")
    ordered = sorted(values)
    if not ordered:
        return None
    rank = max(1, math.ceil(percentile / 100.0 * len(ordered)))
    return ordered[rank - 1]


def burn_rate(errors: int, total: int, slo_target: float = DEFAULT_SLO_TARGET) -> float:
    """Return how fast the error budget is being consumed.

    ``burn = (errors / total) / (1 - slo_target)``.  A burn rate of ``1.0``
    exhausts the budget exactly over the SLO period.  Zero traffic burns
    nothing and returns ``0.0``.
    """
    if not 0 < slo_target < 1:
        raise ValueError("slo_target must be in (0, 1)")
    if errors < 0 or total < 0 or errors > total:
        raise ValueError("errors and total must satisfy 0 <= errors <= total")
    if total == 0:
        return 0.0
    return (errors / total) / (1.0 - slo_target)


@dataclass(frozen=True)
class WindowStats:
    """Aggregates over one window ending at ``end``."""

    window: str
    size_s: int
    end: float
    requests: int
    errors: int
    error_rate: float
    burn_rate: float
    p50: float | None
    p95: float | None
    p99: float | None

    def to_dict(self) -> dict:
        return asdict(self)


def _validate_windows(windows: Mapping[str, int]) -> dict[str, int]:
    if not windows:
        raise ValueError("at least one window is required")
    result: dict[str, int] = {}
    for name, size in windows.items():
        if not isinstance(name, str) or not name:
            raise ValueError("window names must be non-empty strings")
        if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
            raise ValueError(f"window {name!r} must have a positive integer size")
        result[name] = size
    return dict(sorted(result.items(), key=lambda item: (item[1], item[0])))


class MultiWindowAggregator:
    """Sliding-window aggregator tolerant of bounded out-of-order input."""

    def __init__(
        self,
        windows: Mapping[str, int] | None = None,
        *,
        slo_target: float = DEFAULT_SLO_TARGET,
        lateness_s: float = DEFAULT_LATENESS_S,
    ) -> None:
        if not 0 < slo_target < 1:
            raise ValueError("slo_target must be in (0, 1)")
        if isinstance(lateness_s, bool) or not isinstance(lateness_s, (int, float)) or lateness_s < 0:
            raise ValueError("lateness_s must be a non-negative number")
        self.windows = _validate_windows(WINDOWS if windows is None else windows)
        self.slo_target = float(slo_target)
        self.lateness_s = float(lateness_s)
        self.watermark: float | None = None
        self.late_dropped = 0
        self.out_of_order = 0
        self._retention = max(self.windows.values()) + self.lateness_s
        # Sorted by (timestamp, sequence); sequence keeps ties stable.
        self._keys: list[tuple[float, int]] = []
        self._events: list[tuple[float, float, bool]] = []
        self._seq = 0

    def __len__(self) -> int:
        return len(self._events)

    def add(self, timestamp: float, latency_ms: float, is_error: bool) -> bool:
        """Record one observation; return ``False`` if it was too late."""
        timestamp = float(timestamp)
        latency_ms = float(latency_ms)
        if not math.isfinite(timestamp) or not math.isfinite(latency_ms) or latency_ms < 0:
            raise ValueError("timestamp and latency_ms must be finite; latency non-negative")
        if self.watermark is not None and timestamp < self.watermark:
            if timestamp < self.watermark - self.lateness_s:
                self.late_dropped += 1
                return False
            self.out_of_order += 1
        key = (timestamp, self._seq)
        self._seq += 1
        index = bisect.bisect_right(self._keys, key)
        self._keys.insert(index, key)
        self._events.insert(index, (timestamp, latency_ms, bool(is_error)))
        if self.watermark is None or timestamp > self.watermark:
            self.watermark = timestamp
            self._evict()
        return True

    def _evict(self) -> None:
        assert self.watermark is not None
        cutoff = self.watermark - self._retention
        index = bisect.bisect_right(self._keys, (cutoff, math.inf))
        if index:
            del self._keys[:index]
            del self._events[:index]

    def stats(self, window: str, now: float | None = None) -> WindowStats:
        """Return aggregates for ``window`` over ``(now - size, now]``.

        ``now`` defaults to the watermark (or ``0.0`` with no data).
        """
        if window not in self.windows:
            raise KeyError(window)
        size = self.windows[window]
        end = float(now) if now is not None else (self.watermark if self.watermark is not None else 0.0)
        lo = bisect.bisect_right(self._keys, (end - size, math.inf))
        hi = bisect.bisect_right(self._keys, (end, math.inf))
        selected: Sequence[tuple[float, float, bool]] = self._events[lo:hi]
        requests = len(selected)
        errors = sum(1 for event in selected if event[2])
        latencies = [event[1] for event in selected]
        p50, p95, p99 = (nearest_rank_percentile(latencies, p) for p in PERCENTILES)
        return WindowStats(
            window=window,
            size_s=size,
            end=end,
            requests=requests,
            errors=errors,
            error_rate=(errors / requests) if requests else 0.0,
            burn_rate=burn_rate(errors, requests, self.slo_target),
            p50=p50,
            p95=p95,
            p99=p99,
        )

    def snapshot(self, now: float | None = None) -> dict[str, WindowStats]:
        """Return :meth:`stats` for every window, shortest first."""
        return {name: self.stats(name, now) for name in self.windows}
