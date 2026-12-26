"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven purely by explicit float timestamps
(seconds) supplied by the caller; nothing reads the wall clock, so identical
inputs always yield identical decisions:

- :class:`TokenBucket`: holds up to ``capacity`` tokens and refills
  continuously at ``rate_per_s``.  Bursts up to ``capacity`` are absorbed.
- :class:`SlidingWindowCounter`: allows ``limit`` units per ``window_s``,
  estimating the sliding window as the current fixed window's count plus the
  previous window's count weighted by how much of it still overlaps.

Each request yields a :class:`Decision` with the allow/deny verdict, the
``retry_after_s`` delay after which the same request would be allowed (if no
other requests arrive), and the remaining quota.  :func:`simulate` replays a
whole trace and adds aggregate rejection statistics.

Invalid parameters and non-monotonic timestamps fail closed with
:class:`ValueError` before any limiter state changes.  Only the Python
standard library is used.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

__all__ = [
    "Decision",
    "Limiter",
    "SimulationResult",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate",
]


def _check_positive(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{field} must be a finite positive number")
    return float(value)


def _check_timestamp(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    if not math.isfinite(value):
        raise ValueError("timestamp must be finite")
    return float(value)


def _check_monotonic(now: float, last: float | None) -> None:
    if last is not None and now < last:
        raise ValueError(f"timestamp {now} precedes previous timestamp {last}")


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``retry_after_s`` is ``0.0`` for allowed requests; for denied ones it is
    the shortest wait after which the same request would be allowed.
    ``remaining`` is the quota left after this decision.
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


class Limiter(Protocol):
    def check_cost(self, cost: float) -> float: ...

    def last_timestamp(self) -> float | None: ...

    def request(self, timestamp: float, cost: float = 1.0) -> Decision: ...


class TokenBucket:
    """Token bucket starting full at the first request's timestamp."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _check_positive(rate_per_s, "rate_per_s")
        self.capacity = _check_positive(capacity, "capacity")
        self._tokens = self.capacity
        self._last: float | None = None

    def check_cost(self, cost: float) -> float:
        cost = _check_positive(cost, "cost")
        if cost > self.capacity:
            raise ValueError(f"cost {cost} exceeds capacity {self.capacity}")
        return cost

    def last_timestamp(self) -> float | None:
        return self._last

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        now = _check_timestamp(timestamp)
        _check_monotonic(now, self._last)
        cost = self.check_cost(cost)

        if self._last is not None:
            refill = (now - self._last) * self.rate_per_s
            self._tokens = min(self.capacity, self._tokens + refill)
        self._last = now

        if self._tokens >= cost:
            self._tokens -= cost
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter over fixed windows aligned to multiples of ``window_s``."""

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _check_positive(limit, "limit")
        self.window_s = _check_positive(window_s, "window_s")
        self._window_index: int | None = None
        self._current = 0.0
        self._previous = 0.0
        self._last: float | None = None

    def check_cost(self, cost: float) -> float:
        cost = _check_positive(cost, "cost")
        if cost > self.limit:
            raise ValueError(f"cost {cost} exceeds limit {self.limit}")
        return cost

    def last_timestamp(self) -> float | None:
        return self._last

    def _advance(self, now: float) -> float:
        """Roll the windows forward to ``now``; return the elapsed window fraction."""
        position = now / self.window_s
        index = math.floor(position)
        if self._window_index is not None and index != self._window_index:
            gap = index - self._window_index
            self._previous = self._current if gap == 1 else 0.0
            self._current = 0.0
        self._window_index = index
        return position - index

    def _retry_after(self, elapsed: float, cost: float) -> float:
        """Shortest wait until ``cost`` fits, assuming no further requests."""
        window = self.window_s
        headroom = self.limit - self._current - cost
        # Still inside the current window: the previous window's weight decays.
        if headroom >= 0 and self._previous > 0:
            needed = 1.0 - headroom / self._previous
            if needed < 1.0:
                return max(0.0, (needed - elapsed) * window)
        # Otherwise wait into the next window, where the current count decays.
        to_next = (1.0 - elapsed) * window
        spare = self.limit - cost
        if self._current <= spare:
            return to_next
        return to_next + (1.0 - spare / self._current) * window

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        now = _check_timestamp(timestamp)
        _check_monotonic(now, self._last)
        cost = self.check_cost(cost)

        elapsed = self._advance(now)
        self._last = now
        estimate = self._previous * (1.0 - elapsed) + self._current

        if estimate + cost <= self.limit:
            self._current += cost
            remaining = self.limit - estimate - cost
            return Decision(now, True, 0.0, max(0.0, remaining))
        retry_after = self._retry_after(elapsed, cost)
        return Decision(now, False, retry_after, max(0.0, self.limit - estimate))


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions plus aggregate rejection statistics."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


def simulate(
    limiter: Limiter, timestamps: Iterable[float], cost: float = 1.0
) -> SimulationResult:
    """Replay ``timestamps`` against ``limiter``, each request costing ``cost``.

    The whole trace is validated (finite, non-decreasing, and not earlier
    than the limiter's last request) before any request is applied.
    """
    trace = [_check_timestamp(t) for t in timestamps]
    cost = limiter.check_cost(cost)
    last = limiter.last_timestamp()
    for now in trace:
        _check_monotonic(now, last)
        last = now

    decisions = tuple(limiter.request(now, cost) for now in trace)
    allowed = sum(1 for d in decisions if d.allowed)
    rejected = len(decisions) - allowed
    return SimulationResult(
        decisions=decisions,
        total=len(decisions),
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / len(decisions) if decisions else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
