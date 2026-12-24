"""Deterministic sliding time-window aggregation for SLO evaluation.

Pure standard library.  :class:`WindowStore` keeps request observations
(timestamp, latency, success flag) and answers, for each standard window
(:data:`WINDOW_SECONDS`: 5m, 1h, 6h) ending at a reference time:

- request ``total``, ``errors`` and ``error_rate``;
- exact nearest-rank ``p50``/``p95``/``p99`` latency over the window;
- the error-budget ``burn_rate`` = error_rate / (1 - target).

Out-of-order observations are accepted when they are no older than
``lateness_seconds`` behind the newest timestamp seen so far; older ones are
dropped and counted in :attr:`WindowStore.late_dropped`.  Zero-traffic
windows report zero totals, ``None`` percentiles and a zero burn rate, so
no division by zero can occur.

Window membership is half-open: an observation at time ``t`` belongs to the
window ending at ``now`` when ``now - window < t <= now``.
"""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "WINDOW_SECONDS",
    "WindowStats",
    "WindowStore",
    "nearest_rank",
]

#: Standard evaluation windows in seconds, keyed by label.
WINDOW_SECONDS: dict[str, int] = {"5m": 300, "1h": 3600, "6h": 21600}


def nearest_rank(sorted_values: list[float], percentile: float) -> float | None:
    """Return the exact nearest-rank percentile of an ascending list.

    The rank is ``ceil(percentile / 100 * n)`` (1-based), clamped to ``[1, n]``.
    Returns ``None`` for an empty list.

    Raises:
        ValueError: When ``percentile`` is not within ``(0, 100]``.
    """
    if isinstance(percentile, bool) or not isinstance(percentile, (int, float)):
        raise ValueError("percentile must be a number")
    if not math.isfinite(percentile) or not 0 < percentile <= 100:
        raise ValueError(f"percentile must be in (0, 100], got {percentile!r}")
    n = len(sorted_values)
    if n == 0:
        return None
    rank = math.ceil(percentile / 100.0 * n)
    # Float error can push ceil() one too high for exact multiples (e.g. 0.29*100).
    # Nudge the rank down while the previous rank still reaches the percentile.
    while rank > 1 and (rank - 1) / n >= percentile / 100.0:
        rank -= 1
    rank = min(max(rank, 1), n)
    return float(sorted_values[rank - 1])


@dataclass(frozen=True)
class WindowStats:
    """Aggregated metrics of one window."""

    window: str
    total: int
    errors: int
    error_rate: float
    p50: float | None
    p95: float | None
    p99: float | None
    burn_rate: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "window": self.window,
            "total": self.total,
            "errors": self.errors,
            "error_rate": self.error_rate,
            "p50": self.p50,
            "p95": self.p95,
            "p99": self.p99,
            "burn_rate": self.burn_rate,
        }


@dataclass
class WindowStore:
    """Sliding-window store of request observations.

    Args:
        slo_target: Availability objective in ``(0, 1)``, e.g. ``0.999``.
        lateness_seconds: How far behind the newest timestamp an observation
            may arrive and still be kept.  Must be ``>= 0``.
    """

    slo_target: float = 0.999
    lateness_seconds: float = 0.0
    late_dropped: int = 0
    _times: list[float] = field(default_factory=list, repr=False)
    _records: list[tuple[float, float, bool]] = field(default_factory=list, repr=False)
    _newest: float | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if isinstance(self.slo_target, bool) or not isinstance(self.slo_target, (int, float)):
            raise ValueError("slo_target must be a number")
        if not math.isfinite(self.slo_target) or not 0 < self.slo_target < 1:
            raise ValueError(f"slo_target must be in (0, 1), got {self.slo_target!r}")
        if isinstance(self.lateness_seconds, bool) or not isinstance(
            self.lateness_seconds, (int, float)
        ):
            raise ValueError("lateness_seconds must be a number")
        if not math.isfinite(self.lateness_seconds) or self.lateness_seconds < 0:
            raise ValueError(f"lateness_seconds must be >= 0, got {self.lateness_seconds!r}")

    @property
    def newest(self) -> float | None:
        """Newest accepted timestamp, or ``None`` when empty."""
        return self._newest

    def __len__(self) -> int:
        return len(self._records)

    def add(self, timestamp: float, latency_ms: float, ok: bool) -> bool:
        """Record one observation; return ``False`` when it is too late.

        Raises:
            ValueError: When ``timestamp`` is not finite, ``latency_ms`` is not
                finite or negative, or ``ok`` is not a bool.
        """
        if isinstance(timestamp, bool) or not isinstance(timestamp, (int, float)):
            raise ValueError("timestamp must be a number")
        if not math.isfinite(timestamp):
            raise ValueError("timestamp must be finite")
        if isinstance(latency_ms, bool) or not isinstance(latency_ms, (int, float)):
            raise ValueError("latency_ms must be a number")
        if not math.isfinite(latency_ms) or latency_ms < 0:
            raise ValueError(f"latency_ms must be a finite value >= 0, got {latency_ms!r}")
        if not isinstance(ok, bool):
            raise ValueError("ok must be a bool")
        timestamp = float(timestamp)
        if self._newest is not None and timestamp < self._newest - self.lateness_seconds:
            self.late_dropped += 1
            return False
        index = bisect.bisect_right(self._times, timestamp)
        self._times.insert(index, timestamp)
        self._records.insert(index, (timestamp, float(latency_ms), ok))
        if self._newest is None or timestamp > self._newest:
            self._newest = timestamp
        return True

    def window_stats(self, window: str, now: float) -> WindowStats:
        """Aggregate the window ``window`` (``5m``, ``1h`` or ``6h``) ending at ``now``.

        Raises:
            ValueError: When ``window`` is unknown or ``now`` is not finite.
        """
        if window not in WINDOW_SECONDS:
            raise ValueError(f"unknown window {window!r}; expected one of {sorted(WINDOW_SECONDS)}")
        if isinstance(now, bool) or not isinstance(now, (int, float)) or not math.isfinite(now):
            raise ValueError("now must be a finite number")
        start = now - WINDOW_SECONDS[window]
        # Records are sorted by timestamp, so the window is a contiguous slice.
        lo = bisect.bisect_right(self._times, start)
        hi = bisect.bisect_right(self._times, now)
        members = self._records[lo:hi]
        total = len(members)
        errors = sum(1 for _, _, ok in members if not ok)
        error_rate = errors / total if total else 0.0
        budget = 1.0 - self.slo_target
        burn_rate = error_rate / budget if total else 0.0
        latencies = sorted(latency for _, latency, _ in members)
        return WindowStats(
            window=window,
            total=total,
            errors=errors,
            error_rate=error_rate,
            p50=nearest_rank(latencies, 50),
            p95=nearest_rank(latencies, 95),
            p99=nearest_rank(latencies, 99),
            burn_rate=burn_rate,
        )

    def all_windows(self, now: float) -> dict[str, WindowStats]:
        """Return :meth:`window_stats` for every standard window, shortest first."""
        return {label: self.window_stats(label, now) for label in WINDOW_SECONDS}
