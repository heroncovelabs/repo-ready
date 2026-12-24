"""Deterministic sliding time windows for latency percentiles and SLO burn rate.

Pure standard library.  A :class:`SlidingWindow` keeps the events that fall in
the half-open interval ``(now - size, now]`` and summarises them as a
:class:`WindowStats`: request and error counts, the error rate, exact
nearest-rank p50/p95/p99 latencies and the error-budget burn rate.

Definitions:

- The nearest-rank ``p``-th percentile of ``n`` sorted values is the value at
  1-based rank ``ceil(p / 100 * n)`` (rank 1 for ``p == 0``).  It is always one
  of the observed values, so no interpolation makes results depend on floating
  point rounding.
- The burn rate is ``error_rate / (1 - slo_target)``: a burn rate of ``1``
  spends the error budget exactly over the SLO period.  A window with no
  traffic has an error rate and burn rate of ``0.0`` and percentiles of
  ``None``; nothing divides by zero.

Events may arrive out of order: they are inserted in timestamp order, so the
statistics depend only on the set of events, never on arrival order.
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

__all__ = [
    "DEFAULT_PERCENTILES",
    "WINDOWS",
    "SlidingWindow",
    "WindowStats",
    "burn_rate",
    "nearest_rank_percentile",
]

#: Window names and their sizes in seconds, in report order.
WINDOWS: Mapping[str, int] = {"5m": 300, "1h": 3600, "6h": 21600}

#: Percentiles reported for every window.
DEFAULT_PERCENTILES: tuple[int, ...] = (50, 95, 99)


def _check_target(slo_target: float) -> float:
    if isinstance(slo_target, bool) or not isinstance(slo_target, (int, float)):
        raise TypeError("slo_target must be a number")
    target = float(slo_target)
    if not math.isfinite(target) or not 0.0 < target < 1.0:
        raise ValueError("slo_target must be strictly between 0 and 1")
    return target


def nearest_rank_percentile(values: Iterable[float], percentile: float) -> float | None:
    """Return the exact nearest-rank ``percentile`` of ``values``.

    ``values`` need not be sorted.  Returns ``None`` for an empty input.
    Raises :class:`ValueError` when ``percentile`` is outside ``[0, 100]``.
    """
    if isinstance(percentile, bool) or not isinstance(percentile, (int, float)):
        raise TypeError("percentile must be a number")
    if not math.isfinite(percentile) or not 0 <= percentile <= 100:
        raise ValueError("percentile must be between 0 and 100")
    ordered = sorted(values)
    if not ordered:
        return None
    return _ranked(ordered, percentile)


def _ranked(ordered: Sequence[float], percentile: float) -> float:
    n = len(ordered)
    # Integer arithmetic where possible avoids ceil(0.95 * 100) == 96 style drift.
    if float(percentile).is_integer():
        rank = -(-int(percentile) * n // 100)
    else:
        rank = math.ceil(percentile / 100.0 * n)
    rank = min(max(rank, 1), n)
    return ordered[rank - 1]


def burn_rate(errors: int, total: int, slo_target: float) -> float:
    """Return the error-budget burn rate for ``errors`` out of ``total``.

    Zero traffic burns no budget and yields ``0.0``.
    """
    target = _check_target(slo_target)
    if errors < 0 or total < 0 or errors > total:
        raise ValueError("errors and total must satisfy 0 <= errors <= total")
    if total == 0:
        return 0.0
    return (errors / total) / (1.0 - target)


@dataclass(frozen=True)
class WindowStats:
    """Summary of one window at one evaluation time."""

    window: str
    size_seconds: int
    start: float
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


class SlidingWindow:
    """Events over the trailing ``size_seconds`` seconds, kept in time order.

    Each event is ``(timestamp, latency, is_error)``.  :meth:`stats` covers the
    half-open interval ``(now - size_seconds, now]``; :meth:`evict` drops
    events that can no longer fall into any window ending at or after a time.
    """

    __slots__ = ("name", "size_seconds", "_events")

    def __init__(self, name: str, size_seconds: float) -> None:
        if isinstance(size_seconds, bool) or not isinstance(size_seconds, (int, float)):
            raise TypeError("size_seconds must be a number")
        if not math.isfinite(size_seconds) or size_seconds <= 0:
            raise ValueError("size_seconds must be positive")
        self.name = name
        self.size_seconds = size_seconds
        self._events: list[tuple[float, float, bool]] = []

    def __len__(self) -> int:
        return len(self._events)

    def add(self, timestamp: float, latency: float, is_error: bool) -> None:
        """Insert an event, keeping timestamp order even when out of order."""
        bisect.insort(self._events, (float(timestamp), float(latency), bool(is_error)))

    def evict(self, now: float) -> int:
        """Drop events at or before ``now - size_seconds``; return the count."""
        cut = bisect.bisect_right(self._events, (now - self.size_seconds, math.inf, True))
        if cut:
            del self._events[:cut]
        return cut

    def stats(self, now: float, slo_target: float) -> WindowStats:
        """Summarise events in ``(now - size_seconds, now]``."""
        start = now - self.size_seconds
        lo = bisect.bisect_right(self._events, (start, math.inf, True))
        hi = bisect.bisect_right(self._events, (now, math.inf, True))
        selected = self._events[lo:hi]
        total = len(selected)
        errors = sum(1 for _, _, err in selected if err)
        latencies = sorted(lat for _, lat, _ in selected)
        p50, p95, p99 = (
            _ranked(latencies, p) if latencies else None for p in DEFAULT_PERCENTILES
        )
        return WindowStats(
            window=self.name,
            size_seconds=int(self.size_seconds),
            start=start,
            end=float(now),
            total=total,
            errors=errors,
            error_rate=(errors / total) if total else 0.0,
            burn_rate=burn_rate(errors, total, slo_target),
            p50=p50,
            p95=p95,
            p99=p99,
        )
