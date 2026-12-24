"""Deterministic rate-limit simulators for API quotas.

Two classic limiters are modelled, both driven purely by explicit float
timestamps (seconds) supplied by the caller; no wall clock is ever read:

- :class:`TokenBucket` holds up to ``capacity`` tokens and refills
  continuously at ``rate_per_s``. A request is allowed when enough tokens are
  available, which lets the bucket absorb bursts up to its capacity.
- :class:`SlidingWindowCounter` approximates a sliding window of length
  ``window_s`` by weighting the previous fixed window's count by how much of
  it still overlaps the sliding window, plus the current window's count.

Each decision reports whether the request was allowed, how long to wait before
an identical request would be allowed (``retry_after_s``) and the remaining
quota. :func:`simulate` replays a whole trace and aggregates rejection stats.
Invalid parameters and non-monotonic timestamps raise :class:`ValueError`.
Only the Python standard library is used.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Union

__all__ = [
    "Decision",
    "SimulationResult",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate",
]

# Absorbs float rounding so a request retried exactly after ``retry_after_s``
# is allowed rather than denied by a hair.
_EPS = 1e-9


def _check_positive(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{field} must be a finite positive number")
    return float(value)


def _check_timestamp(value: object, field: str = "timestamp") -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a number")
    if not math.isfinite(value):
        raise ValueError(f"{field} must be finite")
    return float(value)


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request against a limiter."""

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions plus aggregate rejection stats for a trace."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    denied: int
    rejection_rate: float
    max_retry_after_s: float


class TokenBucket:
    """Token bucket that starts full and refills at ``rate_per_s``."""

    def __init__(self, rate_per_s: float, capacity: float, start_time: float = 0.0) -> None:
        self.rate_per_s = _check_positive(rate_per_s, "rate_per_s")
        self.capacity = _check_positive(capacity, "capacity")
        self._last = _check_timestamp(start_time, "start_time")
        self._tokens = self.capacity

    @property
    def last_timestamp(self) -> float:
        return self._last

    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Try to spend ``cost`` tokens at ``timestamp``."""
        now = _check_timestamp(timestamp)
        cost = _check_positive(cost, "cost")
        if cost > self.capacity:
            raise ValueError("cost must not exceed capacity")
        if now < self._last:
            raise ValueError("timestamps must be non-decreasing")
        self._tokens = min(self.capacity, self._tokens + (now - self._last) * self.rate_per_s)
        self._last = now
        if self._tokens + _EPS >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window-counter limiter allowing ``limit`` units per ``window_s``.

    Fixed windows are aligned to ``start_time``. The estimated usage at time
    ``t`` is ``previous * (1 - elapsed / window_s) + current`` where
    ``elapsed`` is the time since the current fixed window began.
    """

    def __init__(self, limit: float, window_s: float, start_time: float = 0.0) -> None:
        self.limit = _check_positive(limit, "limit")
        self.window_s = _check_positive(window_s, "window_s")
        self._origin = _check_timestamp(start_time, "start_time")
        self._last = self._origin
        self._window_start = self._origin
        self._previous = 0.0
        self._current = 0.0

    @property
    def last_timestamp(self) -> float:
        return self._last

    def _advance(self, now: float) -> None:
        if now < self._window_start + self.window_s:
            return
        windows = math.floor((now - self._origin) / self.window_s)
        new_start = self._origin + windows * self.window_s
        adjacent = new_start - self._window_start <= self.window_s + _EPS
        self._previous = self._current if adjacent else 0.0
        self._current = 0.0
        self._window_start = new_start

    def _estimate(self, now: float) -> float:
        elapsed = now - self._window_start
        weight = max(0.0, 1.0 - elapsed / self.window_s)
        return self._previous * weight + self._current

    def _retry_after(self, now: float, cost: float) -> float:
        budget = self.limit - cost - self._current
        if budget >= 0:
            # The previous window's weight decays linearly within this window.
            ready_at = self._window_start + self.window_s * (1.0 - budget / self._previous)
            return max(0.0, ready_at - now)
        # Wait for the next window, where the current count becomes "previous".
        next_start = self._window_start + self.window_s
        decay = self.window_s * max(0.0, 1.0 - (self.limit - cost) / self._current)
        return next_start + decay - now

    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Try to consume ``cost`` units of quota at ``timestamp``."""
        now = _check_timestamp(timestamp)
        cost = _check_positive(cost, "cost")
        if cost > self.limit:
            raise ValueError("cost must not exceed limit")
        if now < self._last:
            raise ValueError("timestamps must be non-decreasing")
        self._last = now
        self._advance(now)
        estimate = self._estimate(now)
        if estimate + cost <= self.limit + _EPS:
            self._current += cost
            return Decision(now, True, 0.0, max(0.0, self.limit - estimate - cost))
        return Decision(now, False, self._retry_after(now, cost), max(0.0, self.limit - estimate))


Limiter = Union[TokenBucket, SlidingWindowCounter]


def simulate(limiter: Limiter, timestamps: Iterable[float], cost: float = 1.0) -> SimulationResult:
    """Replay ``timestamps`` against ``limiter`` and aggregate the decisions.

    The whole trace is validated before any request is applied, so an invalid
    trace raises :class:`ValueError` without mutating the limiter.
    """
    trace = [_check_timestamp(t) for t in timestamps]
    for earlier, later in zip(trace, trace[1:]):
        if later < earlier:
            raise ValueError("trace timestamps must be non-decreasing")
    if trace and trace[0] < limiter.last_timestamp:
        raise ValueError("trace starts before the limiter's last timestamp")
    decisions = tuple(limiter.acquire(t, cost) for t in trace)
    allowed = sum(1 for d in decisions if d.allowed)
    denied = len(decisions) - allowed
    return SimulationResult(
        decisions=decisions,
        total=len(decisions),
        allowed=allowed,
        denied=denied,
        rejection_rate=denied / len(decisions) if decisions else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
