"""Deterministic rate-limit simulators for API quotas.

Two classic limiters are modelled, both driven purely by explicit float
timestamps (seconds) supplied by the caller; nothing reads the wall clock, so
a given trace always yields the same decisions.

* :class:`TokenBucket` holds up to ``capacity`` tokens, refilled continuously
  at ``rate_per_s``.  A request consumes one token; a full bucket absorbs a
  burst of ``capacity`` requests.
* :class:`SlidingWindowCounter` allows ``limit`` requests per ``window_s``
  using the fixed-window approximation: the previous window's count is
  weighted by the fraction of it still covered by the sliding window.

:func:`simulate` replays a trace of timestamps through a limiter and returns
per-request decisions plus aggregate rejection statistics.  Invalid
parameters and non-monotonic timestamps fail closed with ``ValueError``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

# Tolerance absorbing float rounding so a request retried exactly after
# ``retry_after_s`` is allowed.
_EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of one request at ``timestamp``."""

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
    def acquire(self, timestamp: float) -> Decision: ...


def _positive(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return float(value)


def _timestamp(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    if not math.isfinite(value):
        raise ValueError("timestamp must be finite")
    return float(value)


class _MonotonicClock:
    """Tracks the latest timestamp and rejects any that go backwards."""

    def __init__(self) -> None:
        self._last: float | None = None

    def advance(self, timestamp: object) -> float:
        now = _timestamp(timestamp)
        if self._last is not None and now < self._last:
            raise ValueError("timestamps must be non-decreasing")
        self._last = now
        return now


class TokenBucket:
    """Token bucket starting full with ``capacity`` tokens."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _positive("rate_per_s", rate_per_s)
        self.capacity = _positive("capacity", capacity)
        if self.capacity < 1:
            raise ValueError("capacity must be at least 1 token")
        self._tokens = self.capacity
        self._updated: float | None = None
        self._clock = _MonotonicClock()

    def acquire(self, timestamp: float) -> Decision:
        now = self._clock.advance(timestamp)
        if self._updated is not None:
            elapsed = now - self._updated
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate_per_s)
        self._updated = now

        if self._tokens + _EPSILON >= 1:
            self._tokens = max(0.0, self._tokens - 1)
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (1 - self._tokens) / self.rate_per_s
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter allowing ``limit`` requests per ``window_s``.

    Windows are aligned to multiples of ``window_s`` starting at 0.
    """

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        if self.limit < 1:
            raise ValueError("limit must be at least 1 request")
        self._window_index: int | None = None
        self._current = 0
        self._previous = 0
        self._clock = _MonotonicClock()

    def acquire(self, timestamp: float) -> Decision:
        now = self._clock.advance(timestamp)
        index = math.floor(now / self.window_s)
        if self._window_index is None or index - self._window_index > 1:
            self._previous = 0
            self._current = 0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0
        self._window_index = index

        offset = now - index * self.window_s
        weight = 1 - offset / self.window_s
        estimate = self._previous * weight + self._current

        if estimate + 1 <= self.limit + _EPSILON:
            self._current += 1
            return Decision(now, True, 0.0, max(0.0, self.limit - estimate - 1))
        retry_after = self._retry_after(offset)
        return Decision(now, False, retry_after, max(0.0, self.limit - estimate))

    def _retry_after(self, offset: float) -> float:
        """Seconds until the weighted estimate leaves room for one request."""
        budget = self.limit - 1
        if self._current <= budget:
            # Room appears within this window once the previous count decays.
            target = self.window_s * (1 - (budget - self._current) / self._previous)
            return max(0.0, target - offset)
        # Wait for the next window, where the current count becomes previous.
        target = self.window_s * (1 - budget / self._current)
        return (self.window_s - offset) + target


def bursty_trace(
    burst_size: int,
    bursts: int,
    period_s: float,
    *,
    start_s: float = 0.0,
    spacing_s: float = 0.0,
) -> list[float]:
    """Return timestamps for ``bursts`` bursts of ``burst_size`` requests.

    Bursts begin every ``period_s`` seconds from ``start_s``; requests inside a
    burst are ``spacing_s`` apart.  Raises ``ValueError`` when a burst would
    overlap the next one, which would make the trace non-monotonic.
    """
    for name, count in (("burst_size", burst_size), ("bursts", bursts)):
        if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
            raise ValueError(f"{name} must be a positive integer")
    period = _positive("period_s", period_s)
    start = _timestamp(start_s)
    spacing = _timestamp(spacing_s)
    if spacing < 0:
        raise ValueError("spacing_s must not be negative")
    if bursts > 1 and (burst_size - 1) * spacing >= period:
        raise ValueError("bursts must not overlap")
    return [
        start + burst * period + request * spacing
        for burst in range(bursts)
        for request in range(burst_size)
    ]


def simulate(limiter: Limiter, trace: Iterable[float]) -> SimulationResult:
    """Replay ``trace`` through ``limiter`` and summarise the decisions.

    The whole trace is validated before any request is applied, so a
    non-monotonic or non-finite timestamp leaves the limiter untouched.
    """
    timestamps = list(trace)
    clock = _MonotonicClock()
    for timestamp in timestamps:
        clock.advance(timestamp)

    decisions = tuple(limiter.acquire(timestamp) for timestamp in timestamps)
    allowed = sum(1 for decision in decisions if decision.allowed)
    total = len(decisions)
    rejected = total - allowed
    return SimulationResult(
        decisions=decisions,
        total=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / total if total else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
