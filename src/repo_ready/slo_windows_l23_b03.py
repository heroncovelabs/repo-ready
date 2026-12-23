"""Deterministic sliding time-window aggregation for SLO tracking.

``SlidingWindowAggregator`` stores request events ordered by timestamp and
summarises them over the standard 5m, 1h and 6h windows ending at a given
evaluation time. A window covers the half-open interval ``(now - size, now]``.

Latency percentiles use the exact nearest-rank method: the p-th percentile of
``n`` sorted values is the value at 1-based rank ``ceil(p / 100 * n)``. Rank
and burn-rate arithmetic is done with ``Fraction`` so results do not depend on
floating-point rounding at threshold boundaries.

The burn rate is the observed error rate divided by the error budget
``1 - slo_target``; a burn rate of 1.0 spends the budget exactly over the SLO
period. Windows without traffic report a burn rate of 0.0 and no percentiles.

``evaluate_alerts`` applies multi-window burn-rate policies: an alert fires
only when both its long and its short window burn at or above the threshold,
so a spike that has already ended (short window quiet) does not alert.
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction

WINDOWS: dict[str, int] = {"5m": 300, "1h": 3600, "6h": 21600}

PAGE = "page"
TICKET = "ticket"


def nearest_rank(sorted_values: Sequence[float], pct: float) -> float | None:
    """Return the nearest-rank ``pct`` percentile of ascending ``sorted_values``."""
    if not 0 < pct <= 100:
        raise ValueError(f"percentile must be in (0, 100], got {pct}")
    if not sorted_values:
        return None
    rank = math.ceil(Fraction(str(pct)) * len(sorted_values) / 100)
    return sorted_values[rank - 1]


def burn_rate(errors: int, total: int, slo_target: float) -> float:
    """Return how fast the error budget is consumed; 0.0 when there is no traffic."""
    if not 0 < slo_target < 1:
        raise ValueError(f"slo_target must be in (0, 1), got {slo_target}")
    if total == 0:
        return 0.0
    budget = 1 - Fraction(str(slo_target))
    return float(Fraction(errors, total) / budget)


@dataclass(frozen=True)
class WindowStats:
    window: str
    total: int
    errors: int
    error_rate: float
    burn_rate: float
    p50: float | None
    p95: float | None
    p99: float | None

    def to_dict(self) -> dict[str, object]:
        return {
            "total": self.total,
            "errors": self.errors,
            "error_rate": round(self.error_rate, 6),
            "burn_rate": round(self.burn_rate, 4),
            "p50_ms": self.p50,
            "p95_ms": self.p95,
            "p99_ms": self.p99,
        }


def _event_ts(event: tuple[float, int, float, bool]) -> float:
    return event[0]


class SlidingWindowAggregator:
    """Timestamp-ordered event store that tolerates out-of-order insertion."""

    def __init__(self, windows: Mapping[str, int] = WINDOWS) -> None:
        if not windows:
            raise ValueError("at least one window is required")
        self.windows = dict(windows)
        self._events: list[tuple[float, int, float, bool]] = []
        self._seq = 0

    def __len__(self) -> int:
        return len(self._events)

    def add(self, ts: float, latency_ms: float, is_error: bool) -> None:
        # The sequence number keeps ordering stable for equal timestamps.
        bisect.insort(self._events, (ts, self._seq, latency_ms, is_error))
        self._seq += 1

    def prune(self, now: float) -> None:
        """Drop events that fall outside the largest window ending at ``now``."""
        horizon = now - max(self.windows.values())
        cut = bisect.bisect_right(self._events, horizon, key=_event_ts)
        del self._events[:cut]

    def stats(self, window: str, now: float, slo_target: float) -> WindowStats:
        size = self.windows[window]
        lo = bisect.bisect_right(self._events, now - size, key=_event_ts)
        hi = bisect.bisect_right(self._events, now, key=_event_ts)
        selected = self._events[lo:hi]
        latencies = sorted(event[2] for event in selected)
        total = len(selected)
        errors = sum(1 for event in selected if event[3])
        return WindowStats(
            window=window,
            total=total,
            errors=errors,
            error_rate=errors / total if total else 0.0,
            burn_rate=burn_rate(errors, total, slo_target),
            p50=nearest_rank(latencies, 50),
            p95=nearest_rank(latencies, 95),
            p99=nearest_rank(latencies, 99),
        )

    def snapshot(self, now: float, slo_target: float) -> dict[str, WindowStats]:
        return {name: self.stats(name, now, slo_target) for name in self.windows}


@dataclass(frozen=True)
class AlertPolicy:
    severity: str
    long_window: str
    short_window: str
    threshold: float


# Multi-window thresholds from the Google SRE workbook for a 30-day SLO:
# paging at 2% of the budget per hour, ticketing at 5% of the budget per 6h.
DEFAULT_POLICIES: tuple[AlertPolicy, ...] = (
    AlertPolicy(PAGE, "1h", "5m", 14.4),
    AlertPolicy(TICKET, "6h", "1h", 6.0),
)


@dataclass(frozen=True)
class Alert:
    severity: str
    long_window: str
    short_window: str
    threshold: float
    long_burn_rate: float
    short_burn_rate: float

    def to_dict(self) -> dict[str, object]:
        return {
            "severity": self.severity,
            "long_window": self.long_window,
            "short_window": self.short_window,
            "threshold": self.threshold,
            "long_burn_rate": round(self.long_burn_rate, 4),
            "short_burn_rate": round(self.short_burn_rate, 4),
        }


def evaluate_alerts(
    stats: Mapping[str, WindowStats],
    policies: Sequence[AlertPolicy] = DEFAULT_POLICIES,
) -> list[Alert]:
    """Return the alerts whose long and short windows both meet the threshold."""
    alerts = []
    for policy in policies:
        long_burn = stats[policy.long_window].burn_rate
        short_burn = stats[policy.short_window].burn_rate
        if long_burn >= policy.threshold and short_burn >= policy.threshold:
            alerts.append(
                Alert(
                    severity=policy.severity,
                    long_window=policy.long_window,
                    short_window=policy.short_window,
                    threshold=policy.threshold,
                    long_burn_rate=long_burn,
                    short_burn_rate=short_burn,
                )
            )
    return alerts
