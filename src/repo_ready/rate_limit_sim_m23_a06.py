"""Deterministic token-bucket and sliding-window-counter rate-limit simulators.

Both limiters are driven purely by explicit float timestamps (seconds) passed
by the caller; no wall clock is ever read, so replaying the same trace always
yields the same decisions.

- :class:`TokenBucket` holds up to ``capacity`` tokens and refills at
  ``rate_per_s`` tokens per second.  It starts full, so bursts of up to
  ``capacity`` requests are absorbed immediately.
- :class:`SlidingWindowCounter` keeps counts for fixed windows aligned to
  multiples of ``window_s`` and estimates the rolling count as
  ``previous * (1 - elapsed_fraction) + current``.

Each request yields a :class:`Decision` with the allow/deny verdict, the
``retry_after_s`` delay until the same request would be allowed, and the
remaining quota.  :func:`simulate` replays a whole trace and adds aggregate
rejection statistics.  Invalid parameters and non-monotonic or non-finite
timestamps fail closed with :class:`ValueError`.  Only the standard library is
used.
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

# Tolerance for float comparisons, so that a request retried exactly after
# ``retry_after_s`` is not denied because of rounding error.
_EPS = 1e-9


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


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``retry_after_s`` is ``0.0`` for allowed requests; for denied ones it is
    the delay after which the same request would be allowed, assuming no
    other traffic.  ``remaining`` is the quota left after this decision.
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions plus aggregate rejection statistics."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


class Limiter(Protocol):
    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision: ...


class _MonotonicClock:
    """Tracks the last seen timestamp and rejects any that go backwards."""

    def __init__(self) -> None:
        self._last: float | None = None

    def advance(self, timestamp: object) -> float:
        t = _check_timestamp(timestamp)
        if self._last is not None and t < self._last:
            raise ValueError(f"timestamp {t} precedes previous timestamp {self._last}")
        self._last = t
        return t


class TokenBucket:
    """Token bucket refilling continuously at ``rate_per_s`` up to ``capacity``."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _check_positive(rate_per_s, "rate_per_s")
        self.capacity = _check_positive(capacity, "capacity")
        self._tokens = self.capacity
        self._updated: float | None = None
        self._clock = _MonotonicClock()

    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        cost = _check_positive(cost, "cost")
        if cost > self.capacity:
            raise ValueError(f"cost {cost} exceeds capacity {self.capacity}")
        t = self._clock.advance(timestamp)
        if self._updated is not None:
            refill = (t - self._updated) * self.rate_per_s
            self._tokens = min(self.capacity, self._tokens + refill)
        self._updated = t
        if self._tokens + _EPS >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(t, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(t, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window-counter limiter allowing ``limit`` units per ``window_s``."""

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _check_positive(limit, "limit")
        self.window_s = _check_positive(window_s, "window_s")
        self._window_start: float | None = None
        self._previous = 0.0
        self._current = 0.0
        self._clock = _MonotonicClock()

    def _roll(self, t: float) -> float:
        """Move to the window containing ``t`` and return its start."""
        start = math.floor(t / self.window_s) * self.window_s
        if self._window_start is None or start >= self._window_start + 2 * self.window_s:
            self._previous = 0.0
            self._current = 0.0
        elif start > self._window_start:
            self._previous = self._current
            self._current = 0.0
        self._window_start = start
        return start

    def _retry_after(self, t: float, start: float, cost: float) -> float:
        """Delay until ``previous * (1 - f) + current + cost <= limit``."""
        fraction = (t - start) / self.window_s
        if self._current + cost <= self.limit + _EPS:
            # Wait for the previous window's weight to decay within this window.
            needed = 1.0 - (self.limit - self._current - cost) / self._previous
            return (needed - fraction) * self.window_s
        # Wait for the next window, where the current count becomes previous.
        needed = max(0.0, 1.0 - (self.limit - cost) / self._current)
        return (1.0 - fraction) * self.window_s + needed * self.window_s

    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        cost = _check_positive(cost, "cost")
        if cost > self.limit:
            raise ValueError(f"cost {cost} exceeds limit {self.limit}")
        t = self._clock.advance(timestamp)
        start = self._roll(t)
        weight = 1.0 - (t - start) / self.window_s
        estimated = self._previous * weight + self._current
        if estimated + cost <= self.limit + _EPS:
            self._current += cost
            return Decision(t, True, 0.0, max(0.0, self.limit - estimated - cost))
        retry_after = self._retry_after(t, start, cost)
        return Decision(t, False, retry_after, max(0.0, self.limit - estimated))


def simulate(limiter: Limiter, trace: Iterable[float], cost: float = 1.0) -> SimulationResult:
    """Replay request ``trace`` timestamps through ``limiter``.

    The whole trace is validated before any request is applied, so a
    non-monotonic or non-finite trace raises :class:`ValueError` without
    mutating the limiter.
    """
    timestamps = list(trace)
    clock = _MonotonicClock()
    for timestamp in timestamps:
        clock.advance(timestamp)
    decisions = tuple(limiter.acquire(t, cost) for t in timestamps)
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
