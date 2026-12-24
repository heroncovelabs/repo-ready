"""Deterministic sliding time-window aggregation for SLO tracking.

Pure standard library.  :class:`SlidingWindowAggregator` keeps a time-ordered
buffer of request observations (timestamp in epoch seconds, latency in
milliseconds and an error flag) and answers, for each configured window
(by default :data:`DEFAULT_WINDOWS`: ``5m``, ``1h`` and ``6h``), the request
count, error count, error rate, exact nearest-rank p50/p95/p99 latency and the
error-budget burn rate.

A window named ``w`` of ``size`` seconds evaluated at ``now`` covers the
half-open interval ``(now - size, now]``.  ``now`` defaults to the newest
timestamp seen so far.

Out-of-order observations are accepted while they are no older than the
*lateness horizon*: an observation whose timestamp is strictly below
``max_seen - lateness_s`` is rejected and counted in
:attr:`SlidingWindowAggregator.late_dropped`.  Observations that can no longer
fall in any window are evicted so memory stays bounded by the largest window.

Zero-traffic windows never divide by zero: their error rate and burn rate are
``0.0`` and their percentiles are ``None``.
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass

DEFAULT_WINDOWS: dict[str, int] = {"5m": 300, "1h": 3600, "6h": 21600}
PERCENTILES: tuple[int, ...] = (50, 95, 99)


def nearest_rank_percentile(values: Sequence[float], percentile: float) -> float | None:
    """Return the exact nearest-rank ``percentile`` of ``values``.

    The rank is ``ceil(percentile / 100 * n)`` (at least 1) into the sorted
    values.  Returns ``None`` for an empty sequence.  ``percentile`` must be in
    ``(0, 100]``.
    """
    if not 0 < percentile <= 100:
        raise ValueError(f"percentile must be in (0, 100], got {percentile!r}")
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(percentile / 100.0 * len(ordered)))
    return ordered[rank - 1]


def burn_rate(errors: int, total: int, slo_target: float) -> float:
    """Return the error-budget burn rate for ``errors`` out of ``total``.

    The burn rate is the observed error rate divided by the error budget
    ``1 - slo_target``.  A window with no traffic burns nothing (``0.0``).
    """
    if not 0 < slo_target < 1:
        raise ValueError(f"slo_target must be in (0, 1), got {slo_target!r}")
    if total <= 0:
        return 0.0
    budget = 1.0 - slo_target
    return (errors / total) / budget


@dataclass(frozen=True)
class WindowStats:
    """Aggregated metrics for one window."""

    window: str
    seconds: int
    total: int
    errors: int
    error_rate: float
    burn_rate: float
    p50: float | None
    p95: float | None
    p99: float | None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


class SlidingWindowAggregator:
    """Time-ordered buffer of observations with sliding-window statistics."""

    def __init__(
        self,
        windows: Mapping[str, int] | None = None,
        *,
        lateness_s: float = 0.0,
        slo_target: float = 0.999,
    ) -> None:
        windows = dict(DEFAULT_WINDOWS if windows is None else windows)
        if not windows:
            raise ValueError("at least one window is required")
        for name, size in windows.items():
            if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
                raise ValueError(f"window {name!r} must have a positive integer size")
        if lateness_s < 0 or not math.isfinite(lateness_s):
            raise ValueError("lateness_s must be a finite non-negative number")
        burn_rate(0, 0, slo_target)  # validates slo_target
        self.windows: dict[str, int] = dict(sorted(windows.items(), key=lambda kv: (kv[1], kv[0])))
        self.lateness_s = float(lateness_s)
        self.slo_target = float(slo_target)
        self._max_window = max(self.windows.values())
        # Sorted by (timestamp, sequence) so equal timestamps keep arrival order.
        self._events: list[tuple[float, int, float, bool]] = []
        self._seq = 0
        self.max_seen: float | None = None
        self.accepted = 0
        self.late_dropped = 0

    @property
    def watermark(self) -> float | None:
        """Oldest timestamp still accepted, or ``None`` before any data."""
        if self.max_seen is None:
            return None
        return self.max_seen - self.lateness_s

    def add(self, ts: float, latency_ms: float, error: bool) -> bool:
        """Record one observation; return ``False`` if it was too late."""
        ts = float(ts)
        watermark = self.watermark
        if watermark is not None and ts < watermark:
            self.late_dropped += 1
            return False
        bisect.insort(self._events, (ts, self._seq, float(latency_ms), bool(error)))
        self._seq += 1
        self.accepted += 1
        if self.max_seen is None or ts > self.max_seen:
            self.max_seen = ts
            self._evict()
        return True

    def advance(self, now: float) -> None:
        """Move the clock forward to ``now`` (never backwards) and evict."""
        if self.max_seen is None or now > self.max_seen:
            self.max_seen = float(now)
            self._evict()

    def _evict(self) -> None:
        if self.max_seen is None:
            return
        cutoff = self.max_seen - self._max_window
        # Keep events with ts > cutoff; anything at or below never re-enters.
        idx = bisect.bisect_right(self._events, (cutoff, math.inf))
        if idx:
            del self._events[:idx]

    def __len__(self) -> int:
        return len(self._events)

    def stats(self, window: str, now: float | None = None) -> WindowStats:
        """Return :class:`WindowStats` for ``window`` ending at ``now``."""
        if window not in self.windows:
            raise KeyError(window)
        size = self.windows[window]
        if now is None:
            now = self.max_seen
        if now is None:
            selected: list[tuple[float, int, float, bool]] = []
        else:
            lo = bisect.bisect_right(self._events, (now - size, math.inf))
            hi = bisect.bisect_right(self._events, (now, math.inf))
            selected = self._events[lo:hi]
        total = len(selected)
        errors = sum(1 for event in selected if event[3])
        latencies = [event[2] for event in selected]
        pct = {p: nearest_rank_percentile(latencies, p) for p in PERCENTILES}
        return WindowStats(
            window=window,
            seconds=size,
            total=total,
            errors=errors,
            error_rate=(errors / total) if total else 0.0,
            burn_rate=burn_rate(errors, total, self.slo_target),
            p50=pct[50],
            p95=pct[95],
            p99=pct[99],
        )

    def all_stats(self, now: float | None = None) -> dict[str, WindowStats]:
        """Return stats for every window, ordered by window size."""
        return {name: self.stats(name, now) for name in self.windows}
