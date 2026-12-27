"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven by explicit float timestamps (seconds)
supplied by the caller.  No wall-clock time is read and only the standard
library is used:

* ``TokenBucket`` refills ``rate_per_s`` tokens per second up to ``capacity``
  and starts full, so bursts up to ``capacity`` are absorbed immediately.
* ``SlidingWindowCounter`` allows at most ``limit`` granted requests in any
  window of ``window_s`` seconds.  A grant at time ``ts`` counts for requests
  in ``(t - window_s, t]``.

Every ``try_acquire`` returns a ``Decision`` with the allow/deny outcome,
``retry_after_s`` (0.0 when allowed) and the remaining quota.  ``simulate``
runs a whole trace of timestamps and aggregates rejection statistics.

Invalid parameters, non-finite or non-monotonic timestamps raise ``ValueError``.
Validation happens before any state is changed, so a rejected call leaves the
limiter untouched.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request at ``timestamp``."""

    allowed: bool
    timestamp: float
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationStats:
    """Aggregate rejection statistics for a simulated trace."""

    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


@dataclass(frozen=True)
class SimulationReport:
    """Per-request decisions plus aggregate statistics."""

    decisions: tuple[Decision, ...]
    stats: SimulationStats


def _number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _positive(name: str, value: object) -> float:
    result = _number(name, value)
    if result <= 0:
        raise ValueError(f"{name} must be positive")
    return result


def _positive_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def _timestamp(value: object, last: float | None) -> float:
    result = _number("timestamp", value)
    if last is not None and result < last:
        raise ValueError("timestamps must be monotonic non-decreasing")
    return result


class TokenBucket:
    """Token bucket that starts full and refills continuously."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _positive("rate_per_s", rate_per_s)
        self.capacity = _positive("capacity", capacity)
        self._tokens = self.capacity
        self._last: float | None = None

    def try_acquire(self, now: float, cost: float = 1.0) -> Decision:
        """Attempt to take ``cost`` tokens at time ``now``."""
        t = _timestamp(now, self._last)
        cost = _positive("cost", cost)
        if cost > self.capacity:
            raise ValueError("cost must not exceed capacity")
        if self._last is not None:
            self._tokens = min(
                self.capacity, self._tokens + (t - self._last) * self.rate_per_s
            )
        self._last = t
        if self._tokens >= cost:
            self._tokens -= cost
            return Decision(True, t, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(False, t, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter granting at most ``limit`` requests per window."""

    def __init__(self, limit: int, window_s: float) -> None:
        self.limit = _positive_int("limit", limit)
        self.window_s = _positive("window_s", window_s)
        self._events: deque[float] = deque()
        self._last: float | None = None

    def try_acquire(self, now: float) -> Decision:
        """Attempt one request at time ``now``."""
        t = _timestamp(now, self._last)
        self._last = t
        while self._events and self._events[0] <= t - self.window_s:
            self._events.popleft()
        if len(self._events) < self.limit:
            self._events.append(t)
            return Decision(True, t, 0.0, float(self.limit - len(self._events)))
        retry_after = self._events[0] + self.window_s - t
        return Decision(False, t, retry_after, 0.0)


def _validate_trace(timestamps: Iterable[object], last: float | None) -> tuple[float, ...]:
    values: list[float] = []
    for raw in timestamps:
        t = _timestamp(raw, values[-1] if values else last)
        values.append(t)
    return tuple(values)


def simulate(
    limiter: TokenBucket | SlidingWindowCounter, timestamps: Iterable[object]
) -> SimulationReport:
    """Run ``timestamps`` through ``limiter`` and aggregate the outcomes.

    The whole trace is validated before the first request is applied, so an
    invalid trace raises ``ValueError`` without touching the limiter.
    """
    trace = _validate_trace(timestamps, getattr(limiter, "_last", None))
    decisions = tuple(limiter.try_acquire(t) for t in trace)
    total = len(decisions)
    allowed = sum(1 for d in decisions if d.allowed)
    rejected = total - allowed
    stats = SimulationStats(
        total=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=(rejected / total) if total else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
    return SimulationReport(decisions=decisions, stats=stats)
