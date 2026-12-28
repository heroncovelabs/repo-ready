"""Deterministic token-bucket and sliding-window-counter rate-limit simulators.

Both limiters are driven purely by explicit float timestamps (seconds), never
by the wall clock, so a request trace always yields the same decisions.

* :class:`TokenBucket` holds up to ``capacity`` tokens and refills at
  ``rate`` tokens per second; every request spends one token.
* :class:`SlidingWindowCounter` allows ``limit`` requests per ``window_s``
  seconds, estimating the rolling count from the current fixed window plus
  the previous window weighted by how much of it still overlaps.

Each call to ``allow`` returns a :class:`Decision` with the verdict, how long
to wait before the next request could pass (``retry_after_s``) and the
remaining quota.  :func:`simulate` replays a whole trace and aggregates the
rejection stats into a :class:`SimulationReport`.

Invalid parameters and out-of-order or non-finite timestamps raise
``ValueError`` before any state is changed.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

# Absorbs float rounding in refill arithmetic, e.g. (0.3 - 0.2) * 10 < 1.
_EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    """The outcome of one request at ``timestamp``."""

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationReport:
    """Per-request decisions plus aggregate rejection stats for one trace."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


class Limiter(Protocol):
    def allow(self, timestamp: float) -> Decision: ...


def _positive(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return float(value)


def _timestamp(value: float, previous: float | None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    if not math.isfinite(value):
        raise ValueError("timestamp must be finite")
    if previous is not None and value < previous:
        raise ValueError(f"timestamp {value} precedes previous timestamp {previous}")
    return float(value)


class TokenBucket:
    """A bucket of ``capacity`` tokens refilled at ``rate`` tokens per second.

    The bucket starts full at the first request's timestamp.
    """

    def __init__(self, rate: float, capacity: float) -> None:
        self.rate = _positive(rate, "rate")
        self.capacity = _positive(capacity, "capacity")
        if self.capacity < 1:
            raise ValueError("capacity must hold at least one token")
        self._tokens = self.capacity
        self._last: float | None = None

    def allow(self, timestamp: float) -> Decision:
        now = _timestamp(timestamp, self._last)
        if self._last is not None:
            refill = (now - self._last) * self.rate
            self._tokens = min(self.capacity, self._tokens + refill)
        self._last = now
        if self._tokens + _EPSILON >= 1:
            self._tokens = max(0.0, self._tokens - 1)
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (1 - self._tokens) / self.rate
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """At most ``limit`` requests per rolling ``window_s`` seconds.

    Fixed windows are aligned to multiples of ``window_s``.  The rolling count
    is ``previous * (1 - elapsed / window_s) + current``, where ``elapsed`` is
    the time since the current window started.  Rejected requests are not
    counted.
    """

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _positive(limit, "limit")
        self.window_s = _positive(window_s, "window_s")
        if self.limit < 1:
            raise ValueError("limit must allow at least one request")
        self._window_start: float | None = None
        self._previous = 0.0
        self._current = 0.0
        self._last: float | None = None

    def allow(self, timestamp: float) -> Decision:
        now = _timestamp(timestamp, self._last)
        self._last = now
        self._advance(now)
        start = self._window_start
        elapsed = now - start
        estimate = self._previous * (1 - elapsed / self.window_s) + self._current
        if estimate + 1 <= self.limit + _EPSILON:
            self._current += 1
            return Decision(now, True, 0.0, max(0.0, self.limit - estimate - 1))
        if self._current + 1 <= self.limit + _EPSILON:
            # Wait inside this window until the previous one has decayed enough.
            budget = self.limit - 1 - self._current
            ready_at = start + self._decay_time(self._previous, budget)
        else:
            # This window is full; wait into the next one, where it decays.
            ready_at = start + self.window_s + self._decay_time(self._current, self.limit - 1)
        return Decision(now, False, max(0.0, ready_at - now), max(0.0, self.limit - estimate))

    def _advance(self, now: float) -> None:
        start = math.floor(now / self.window_s) * self.window_s
        if self._window_start is None or start >= self._window_start + 2 * self.window_s:
            self._previous = 0.0
            self._current = 0.0
        elif start > self._window_start:
            self._previous = self._current
            self._current = 0.0
        self._window_start = start

    def _decay_time(self, weighted: float, budget: float) -> float:
        """Seconds into a window until ``weighted * (1 - t / window_s) <= budget``."""
        if weighted <= budget:
            return 0.0
        return self.window_s * (1 - budget / weighted)


def simulate(limiter: Limiter, timestamps: Iterable[float]) -> SimulationReport:
    """Replay ``timestamps`` (one request each) through ``limiter``.

    The whole trace is validated as finite and non-decreasing before the
    limiter sees any request, so a bad trace leaves the limiter untouched.
    """
    trace: list[float] = []
    for value in timestamps:
        trace.append(_timestamp(value, trace[-1] if trace else None))
    decisions = tuple(limiter.allow(t) for t in trace)
    allowed = sum(d.allowed for d in decisions)
    total = len(decisions)
    return SimulationReport(
        decisions=decisions,
        total=total,
        allowed=allowed,
        rejected=total - allowed,
        rejection_rate=(total - allowed) / total if total else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
