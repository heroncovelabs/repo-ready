"""Deterministic rate-limit simulators for API quotas.

Two classic limiters are provided, both driven purely by explicit float
timestamps (seconds) supplied by the caller, so simulations never consult a
wall clock and always replay identically:

* :class:`TokenBucket` starts full with ``capacity`` tokens and refills
  continuously at ``rate_per_s`` tokens per second, absorbing bursts up to
  ``capacity``.
* :class:`SlidingWindowCounter` admits at most ``limit`` units per
  ``window_s`` seconds, estimating the rolling count as the current fixed
  window's count plus the previous window's count weighted by how much of it
  still overlaps the sliding window.  Windows are aligned to multiples of
  ``window_s``.

Each request yields a :class:`Decision` carrying the allow/deny verdict, the
``retry_after_s`` delay after which the same request would be admitted, and
the remaining quota.  :func:`simulate` replays a whole trace and aggregates
rejection statistics.  Invalid parameters and non-monotonic timestamps fail
closed with ``ValueError``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

# Absorbs float rounding so a request retried exactly ``retry_after_s`` later
# is admitted even when refill arithmetic lands a hair below the cost.
_EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request."""

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions and aggregate statistics for a trace."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


class Limiter(Protocol):
    def request(self, timestamp: float, cost: float = 1.0) -> Decision: ...


def _positive(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return float(value)


def _timestamp(value: float, last: float | None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    if not math.isfinite(value):
        raise ValueError("timestamp must be finite")
    if last is not None and value < last:
        raise ValueError("timestamps must be monotonically non-decreasing")
    return float(value)


class TokenBucket:
    """Token bucket that starts full and refills continuously."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _positive("rate_per_s", rate_per_s)
        self.capacity = _positive("capacity", capacity)
        self._tokens = self.capacity
        self._last: float | None = None

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        now = _timestamp(timestamp, self._last)
        cost = _positive("cost", cost)
        if cost > self.capacity:
            raise ValueError("cost exceeds capacity and can never be admitted")
        if self._last is not None:
            elapsed = now - self._last
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate_per_s)
        self._last = now

        if self._tokens + _EPSILON >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter approximating a rolling ``window_s`` quota."""

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        self._window_index: int | None = None
        self._current = 0.0
        self._previous = 0.0
        self._last: float | None = None

    def _advance(self, now: float) -> float:
        """Roll windows forward to ``now``; return elapsed time in the window."""
        index = math.floor(now / self.window_s)
        if self._window_index is not None and index != self._window_index:
            if index == self._window_index + 1:
                self._previous = self._current
            else:
                self._previous = 0.0
            self._current = 0.0
        self._window_index = index
        return now - index * self.window_s

    def _estimate(self, elapsed: float) -> float:
        overlap = 1.0 - elapsed / self.window_s
        return self._previous * overlap + self._current

    def _retry_after(self, elapsed: float, cost: float) -> float:
        headroom = self.limit - self._current - cost
        if self._previous > 0 and headroom >= 0:
            # The previous window's weight decays enough within this window.
            needed = self.window_s * (1.0 - headroom / self._previous)
            return max(0.0, needed - elapsed)
        # Wait for the next window, where the current count becomes "previous".
        to_next = self.window_s - elapsed
        needed = self.window_s * (1.0 - (self.limit - cost) / self._current)
        return to_next + max(0.0, needed)

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        now = _timestamp(timestamp, self._last)
        cost = _positive("cost", cost)
        if cost > self.limit:
            raise ValueError("cost exceeds limit and can never be admitted")
        self._last = now
        elapsed = self._advance(now)
        estimate = self._estimate(elapsed)

        if estimate + cost <= self.limit + _EPSILON:
            self._current += cost
            return Decision(now, True, 0.0, max(0.0, self.limit - estimate - cost))
        retry_after = self._retry_after(elapsed, cost)
        return Decision(now, False, retry_after, max(0.0, self.limit - estimate))


def simulate(limiter: Limiter, timestamps: Iterable[float], cost: float = 1.0) -> SimulationResult:
    """Replay a trace of request ``timestamps`` through ``limiter``.

    Timestamps must be monotonically non-decreasing; otherwise ``ValueError``
    is raised before any request is applied.
    """
    trace: list[float] = []
    for value in timestamps:
        trace.append(_timestamp(value, trace[-1] if trace else None))

    decisions = tuple(limiter.request(moment, cost) for moment in trace)
    allowed = sum(1 for decision in decisions if decision.allowed)
    rejected = len(decisions) - allowed
    return SimulationResult(
        decisions=decisions,
        total=len(decisions),
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / len(decisions) if decisions else 0.0,
        max_retry_after_s=max((decision.retry_after_s for decision in decisions), default=0.0),
    )
