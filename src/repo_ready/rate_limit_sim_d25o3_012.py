"""Deterministic rate-limit simulators for API quotas.

Two limiters share the same interface, ``check(timestamp) -> Decision``:

* :class:`TokenBucket` holds up to ``capacity`` tokens, refills continuously at
  ``rate`` tokens per second and spends one token per allowed request.
* :class:`SlidingWindowCounter` allows ``limit`` requests per ``window_s``
  seconds, estimating usage as the current fixed window's count plus the
  previous window's count weighted by how much of it is still in view.

:func:`simulate_trace` replays a trace of request timestamps (repeat a
timestamp to model a burst) and returns every decision plus aggregate stats.

Time only ever comes from the caller; no clock is read.  Floats are taken at
their printed decimal value and all state is kept as exact fractions, so a
refill of 0.1 s at 10 tokens/s is exactly one token and nothing drifts over
long traces.  Every invalid parameter or timestamp raises ``ValueError``
without changing limiter state.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``remaining`` is the quota left after the request and may be fractional.
    ``retry_after_s`` is 0.0 when allowed; when denied, a retry at
    ``timestamp + retry_after_s`` succeeds if nothing else is sent before.
    It is ``math.inf`` if that moment is too late to express as a float.
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float

    def to_dict(self) -> dict[str, object]:
        return {
            "timestamp": self.timestamp,
            "allowed": self.allowed,
            "retry_after_s": self.retry_after_s,
            "remaining": self.remaining,
        }


@dataclass(frozen=True)
class SimulationReport:
    """Per-request decisions of a trace and its aggregate rejection stats."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_consecutive_rejections: int
    max_retry_after_s: float

    def to_dict(self) -> dict[str, object]:
        return {
            "decisions": [decision.to_dict() for decision in self.decisions],
            "total": self.total,
            "allowed": self.allowed,
            "rejected": self.rejected,
            "rejection_rate": self.rejection_rate,
            "max_consecutive_rejections": self.max_consecutive_rejections,
            "max_retry_after_s": self.max_retry_after_s,
        }


class TokenBucket:
    """Token bucket that is full when the first request arrives.

    ``rate`` (tokens per second) must be positive and ``capacity`` at least 1,
    since a smaller bucket could never admit a request.
    """

    def __init__(self, rate: float, capacity: float) -> None:
        self.rate = _positive(rate, "rate")
        self.capacity = _positive(capacity, "capacity")
        if self.capacity < 1:
            raise ValueError("capacity must be at least 1")
        self._rate = _exact(self.rate)
        self._capacity = _exact(self.capacity)
        self.reset()

    def reset(self) -> None:
        """Refill the bucket and forget the last timestamp."""
        self.last_timestamp: float | None = None
        self._tokens = self._capacity

    def check(self, timestamp: float) -> Decision:
        """Decide one request at ``timestamp``, which must not go backwards."""
        now = _next_timestamp(timestamp, self.last_timestamp)
        if self.last_timestamp is not None:
            elapsed = _exact(now) - _exact(self.last_timestamp)
            self._tokens = min(self._capacity, self._tokens + elapsed * self._rate)
        self.last_timestamp = now
        if self._tokens >= 1:
            self._tokens -= 1
            return Decision(now, True, 0.0, float(self._tokens))
        ready = _exact(now) + (1 - self._tokens) / self._rate
        return Decision(now, False, _retry_after(now, ready), float(self._tokens))


class SlidingWindowCounter:
    """Sliding-window counter over fixed windows aligned to timestamp 0.

    ``limit`` must be a positive integer and ``window_s`` a positive number of
    seconds.  Denied requests do not count towards usage.
    """

    def __init__(self, limit: int, window_s: float) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("limit must be a positive integer")
        _positive(limit, "limit")
        self.limit = limit
        self.window_s = _positive(window_s, "window_s")
        self._window = _exact(self.window_s)
        self.reset()

    def reset(self) -> None:
        """Clear all counts and forget the last timestamp."""
        self.last_timestamp: float | None = None
        self._index = 0
        self._previous = 0
        self._current = 0

    def check(self, timestamp: float) -> Decision:
        """Decide one request at ``timestamp``, which must not go backwards."""
        now = _next_timestamp(timestamp, self.last_timestamp)
        self.last_timestamp = now
        index = _exact(now) // self._window
        if index != self._index:
            self._previous = self._current if index == self._index + 1 else 0
            self._current = 0
            self._index = index
        elapsed = _exact(now) - index * self._window
        used = self._current + self._previous * (1 - elapsed / self._window)
        if used + 1 <= self.limit:
            self._current += 1
            return Decision(now, True, 0.0, float(self.limit - used - 1))
        return Decision(now, False, _retry_after(now, self._ready_at()), float(self.limit - used))

    def _ready_at(self) -> Fraction:
        """Return the earliest time at which a denied request would fit."""
        if self._current < self.limit:
            # Wait for the previous window's weight to decay far enough.
            start, decaying, spare = self._index, self._previous, self.limit - 1 - self._current
        else:
            # This window is full, so its own count must decay in the next one.
            start, decaying, spare = self._index + 1, self._current, self.limit - 1
        return (start + 1 - Fraction(spare, decaying)) * self._window


def simulate_trace(
    limiter: TokenBucket | SlidingWindowCounter, timestamps: Iterable[float]
) -> SimulationReport:
    """Replay ``timestamps`` through ``limiter`` and summarize the outcome.

    The whole trace is validated before the first request is decided: a
    non-numeric, non-finite or decreasing timestamp raises ``ValueError`` and
    leaves the limiter untouched.  The limiter keeps its state afterwards, so
    a trace can be continued; call ``reset()`` to start over.  An empty trace
    has a rejection rate of 0.0.
    """
    if not isinstance(limiter, (TokenBucket, SlidingWindowCounter)):
        raise TypeError("limiter must be a TokenBucket or SlidingWindowCounter")
    if not isinstance(timestamps, Iterable):
        raise ValueError("timestamps must be an iterable of numbers")
    trace: list[float] = []
    last = limiter.last_timestamp
    for timestamp in timestamps:
        last = _next_timestamp(timestamp, last)
        trace.append(last)

    decisions = tuple(limiter.check(timestamp) for timestamp in trace)
    rejected = streak = longest = 0
    for decision in decisions:
        streak = 0 if decision.allowed else streak + 1
        rejected += not decision.allowed
        longest = max(longest, streak)
    total = len(decisions)
    return SimulationReport(
        decisions=decisions,
        total=total,
        allowed=total - rejected,
        rejected=rejected,
        rejection_rate=rejected / total if total else 0.0,
        max_consecutive_rejections=longest,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )


def _retry_after(now: float, ready: Fraction) -> float:
    """Return a delay for which the float sum ``now + delay`` reaches ``ready``."""
    try:
        target = float(ready)
        if _exact(target) < ready:
            target = math.nextafter(target, math.inf)
        delay = float(ready - _exact(now))
        if now + delay < target:
            # Rounding fell short: round the exact float distance up instead.
            distance = Fraction(target) - Fraction(now)
            delay = float(distance)
            if Fraction(delay) < distance:
                delay = math.nextafter(delay, math.inf)
    except OverflowError:
        return math.inf
    return delay


def _exact(value: float) -> Fraction:
    """Return the decimal value ``value`` prints as, e.g. exactly 1/10 for 0.1."""
    return Fraction(repr(value))


def _finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    try:
        # float() of the base value also normalizes float subclasses.
        number = float(value)
    except OverflowError:
        raise ValueError(f"{name} is too large") from None
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _positive(value: object, name: str) -> float:
    number = _finite(value, name)
    if number <= 0:
        raise ValueError(f"{name} must be positive")
    return number


def _next_timestamp(value: object, last: float | None) -> float:
    number = _finite(value, "timestamp")
    if last is not None and number < last:
        raise ValueError(f"timestamps must be non-decreasing: {number!r} follows {last!r}")
    return number
