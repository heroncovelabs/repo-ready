"""Deterministic token-bucket and sliding-window-counter rate-limit simulators.

Both limiters are driven entirely by explicit float timestamps supplied by the
caller (seconds on any monotonic clock); nothing here reads the wall clock, so
a given trace always produces the same decisions.  Every request costs one
unit of quota.

* :class:`TokenBucket` holds up to ``capacity`` tokens and refills continuously
  at ``rate`` tokens per second, so it absorbs bursts of up to ``capacity``
  requests and then admits a steady ``rate`` requests per second.
* :class:`SlidingWindowCounter` admits ``limit`` requests per ``window_s``
  seconds, estimating the rolling count as the current fixed window's count
  plus the previous window's count weighted by how much of it still overlaps
  the sliding window.

:func:`simulate` replays a trace of request timestamps against a limiter and
returns per-request decisions plus aggregate rejection statistics.

Invalid parameters fail closed: non-positive or non-finite rates, capacities,
limits and windows, non-finite timestamps, and timestamps that go backwards
all raise ``ValueError`` before any limiter state is changed.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

# Absorbs float rounding so that, e.g., 0.1 s at 10 tokens/s refills exactly
# one token instead of 0.9999999999999999.
_EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request.

    ``retry_after_s`` is 0.0 for allowed requests; for denied requests it is
    the time until a request would be allowed if no other traffic arrived.
    ``remaining`` is the quota left after the decision.
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions and aggregate statistics for a replayed trace."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


class Limiter(Protocol):
    def acquire(self, now: float) -> Decision: ...


def _positive_finite(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return float(value)


def _finite_timestamp(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    if not math.isfinite(value):
        raise ValueError("timestamp must be finite")
    return float(value)


class _MonotonicClock:
    """Tracks the last timestamp seen and rejects time moving backwards."""

    def __init__(self) -> None:
        self._last: float | None = None

    def advance(self, now: float) -> float:
        now = _finite_timestamp(now)
        if self._last is not None and now < self._last:
            raise ValueError("timestamps must be non-decreasing")
        self._last = now
        return now


class TokenBucket:
    """Token bucket starting full with ``capacity`` tokens, refilling at ``rate``/s."""

    def __init__(self, rate: float, capacity: float) -> None:
        self.rate = _positive_finite("rate", rate)
        self.capacity = _positive_finite("capacity", capacity)
        if self.capacity < 1:
            raise ValueError("capacity must be at least 1 token")
        self._tokens = self.capacity
        self._clock = _MonotonicClock()
        self._last_refill: float | None = None

    def acquire(self, now: float) -> Decision:
        now = self._clock.advance(now)
        if self._last_refill is not None:
            refilled = self._tokens + (now - self._last_refill) * self.rate
            self._tokens = min(self.capacity, refilled)
        self._last_refill = now

        if self._tokens + _EPSILON >= 1.0:
            self._tokens = max(0.0, self._tokens - 1.0)
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (1.0 - self._tokens) / self.rate
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter admitting ``limit`` requests per ``window_s`` seconds.

    Fixed windows are aligned to multiples of ``window_s`` on the timestamp
    axis; only allowed requests are counted.
    """

    def __init__(self, limit: int, window_s: float) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer")
        self.limit = limit
        self.window_s = _positive_finite("window_s", window_s)
        self._clock = _MonotonicClock()
        self._window_index: int | None = None
        self._current = 0
        self._previous = 0

    def acquire(self, now: float) -> Decision:
        now = self._clock.advance(now)
        self._roll(math.floor(now / self.window_s))
        window_start = self._window_index * self.window_s
        elapsed_fraction = (now - window_start) / self.window_s

        estimate = self._previous * (1.0 - elapsed_fraction) + self._current
        if estimate + 1.0 <= self.limit + _EPSILON:
            self._current += 1
            return Decision(now, True, 0.0, max(0.0, self.limit - estimate - 1.0))
        retry_at = self._next_allowed_time(window_start)
        return Decision(now, False, max(0.0, retry_at - now), max(0.0, self.limit - estimate))

    def _roll(self, index: int) -> None:
        if self._window_index is None or index == self._window_index:
            self._window_index = index
            return
        self._previous = self._current if index == self._window_index + 1 else 0
        self._current = 0
        self._window_index = index

    def _next_allowed_time(self, window_start: float) -> float:
        # Solve previous * (1 - f) + current <= limit - 1 for the earliest f,
        # assuming no further requests are admitted in the meantime.
        budget = self.limit - 1 - self._current
        if budget >= 0:
            return window_start + self.window_s * (1.0 - budget / self._previous)
        # The current window alone is full: wait until it becomes the previous
        # window and has decayed enough to admit one more request.
        next_start = window_start + self.window_s
        return next_start + self.window_s * (1.0 - (self.limit - 1) / self._current)


def simulate(limiter: Limiter, timestamps: Iterable[float]) -> SimulationResult:
    """Replay request ``timestamps`` against ``limiter`` and summarise the result.

    The whole trace is validated (finite, non-decreasing) before any request
    is applied, so an invalid trace leaves the limiter untouched.
    """
    trace = [_finite_timestamp(ts) for ts in timestamps]
    for earlier, later in zip(trace, trace[1:]):
        if later < earlier:
            raise ValueError("trace timestamps must be non-decreasing")

    decisions = tuple(limiter.acquire(ts) for ts in trace)
    allowed = sum(1 for decision in decisions if decision.allowed)
    rejected = len(decisions) - allowed
    return SimulationResult(
        decisions=decisions,
        total=len(decisions),
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / len(decisions) if decisions else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
