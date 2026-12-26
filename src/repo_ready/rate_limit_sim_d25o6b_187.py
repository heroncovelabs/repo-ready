"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven entirely by explicit float timestamps
(seconds) supplied by the caller; nothing reads the wall clock, so replaying
the same trace always yields the same decisions.

* :class:`TokenBucket` starts full with ``capacity`` tokens and refills
  continuously at ``rate_per_s``.  Each request consumes one token.
* :class:`SlidingWindowCounter` approximates a sliding window of ``window_s``
  seconds using fixed windows aligned to multiples of ``window_s`` from zero:
  the previous window's count is weighted by how much of it still overlaps
  the sliding window and added to the current window's count.

:func:`simulate` replays a request trace through a limiter and returns the
per-request decisions together with aggregate rejection statistics.

Invalid parameters and non-monotonic timestamps fail closed with
``ValueError`` rather than being clamped or ignored.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

# Tolerance for float rounding so that waiting exactly ``retry_after_s``
# is always enough for the next request to be allowed.
_EPS = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request.

    ``remaining`` is the quota left after this request (tokens for the bucket,
    estimated free slots for the window).  ``retry_after_s`` is zero for
    allowed requests and otherwise the minimum wait before a retry succeeds.
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationReport:
    """Per-request decisions and aggregate rejection statistics for a trace."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


class Limiter(Protocol):
    def acquire(self, timestamp: float) -> Decision: ...


def _positive_finite(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return float(value)


def _timestamp(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    if not math.isfinite(value) or value < 0:
        raise ValueError("timestamp must be a finite non-negative number")
    return float(value)


class _MonotonicClock:
    """Tracks the last seen timestamp and rejects any that go backwards."""

    def __init__(self) -> None:
        self._last: float | None = None

    def advance(self, timestamp: float) -> float:
        now = _timestamp(timestamp)
        if self._last is not None and now < self._last:
            raise ValueError("timestamps must be non-decreasing")
        self._last = now
        return now


class TokenBucket:
    """Token bucket holding up to ``capacity`` tokens, refilled at ``rate_per_s``."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _positive_finite("rate_per_s", rate_per_s)
        self.capacity = _positive_finite("capacity", capacity)
        if self.capacity < 1:
            raise ValueError("capacity must be at least 1 token")
        self._tokens = self.capacity
        self._clock = _MonotonicClock()
        self._last_refill: float | None = None

    def acquire(self, timestamp: float) -> Decision:
        now = self._clock.advance(timestamp)
        if self._last_refill is not None:
            elapsed = now - self._last_refill
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate_per_s)
        self._last_refill = now

        if self._tokens >= 1 - _EPS:
            self._tokens = max(0.0, self._tokens - 1)
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (1 - self._tokens) / self.rate_per_s
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter allowing ``limit`` requests per ``window_s`` seconds."""

    def __init__(self, limit: int, window_s: float) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer")
        self.limit = limit
        self.window_s = _positive_finite("window_s", window_s)
        self._clock = _MonotonicClock()
        self._window_index: int | None = None
        self._previous = 0
        self._current = 0

    def _roll(self, now: float) -> None:
        index = math.floor(now / self.window_s)
        if self._window_index is None or index > self._window_index + 1:
            self._previous = 0
            self._current = 0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0
        self._window_index = index

    def _estimate(self, now: float) -> float:
        window_start = self._window_index * self.window_s
        overlap = 1 - (now - window_start) / self.window_s
        return self._previous * overlap + self._current

    def _retry_after(self, now: float) -> float:
        window_start = self._window_index * self.window_s
        free = self.limit - self._current - 1
        if free >= 0:
            # The previous window's weight must decay until one slot frees up.
            retry_at = window_start + self.window_s * (1 - free / self._previous)
        else:
            # The current window is full: wait until the next window, where
            # this window's count becomes the decaying previous count.
            next_start = window_start + self.window_s
            retry_at = next_start + self.window_s * (1 - (self.limit - 1) / self._current)
        return max(0.0, retry_at - now)

    def acquire(self, timestamp: float) -> Decision:
        now = self._clock.advance(timestamp)
        self._roll(now)
        estimate = self._estimate(now)
        if estimate + 1 <= self.limit + _EPS:
            self._current += 1
            remaining = max(0.0, self.limit - estimate - 1)
            return Decision(now, True, 0.0, remaining)
        remaining = max(0.0, self.limit - estimate)
        return Decision(now, False, self._retry_after(now), remaining)


def simulate(limiter: Limiter, timestamps: Iterable[float]) -> SimulationReport:
    """Replay request ``timestamps`` through ``limiter`` and summarise the result.

    The whole trace is validated before any request is applied, so an invalid
    trace raises ``ValueError`` without mutating the limiter.
    """
    trace = [_timestamp(value) for value in timestamps]
    for earlier, later in zip(trace, trace[1:]):
        if later < earlier:
            raise ValueError("trace timestamps must be non-decreasing")

    decisions = tuple(limiter.acquire(timestamp) for timestamp in trace)
    allowed = sum(1 for decision in decisions if decision.allowed)
    rejected = len(decisions) - allowed
    return SimulationReport(
        decisions=decisions,
        total=len(decisions),
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / len(decisions) if decisions else 0.0,
        max_retry_after_s=max((decision.retry_after_s for decision in decisions), default=0.0),
    )
