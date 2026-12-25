"""Deterministic rate-limit simulators for API quotas.

Two classic limiters are modelled, both driven purely by explicit float
timestamps (seconds) supplied by the caller -- no wall-clock calls are made, so
a given trace always produces the same decisions:

* :class:`TokenBucket` holds up to ``capacity`` tokens and refills continuously
  at ``rate_per_s``.  A request is allowed when enough tokens are available.
* :class:`SlidingWindowCounter` approximates a rolling window by weighting the
  previous fixed window's count by how much of it still overlaps the rolling
  window, plus the current fixed window's count.

Every decision reports whether the request was allowed, how long to wait
before an identical request would be allowed (``retry_after_s``), and the
remaining quota.  :func:`simulate` replays a whole bursty trace and adds
aggregate rejection statistics.

Invalid parameters and non-monotonic timestamps fail closed with
``ValueError``; a rejected call never mutates limiter state.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

# Absolute tolerance absorbing float rounding, so that retrying exactly at
# ``timestamp + retry_after_s`` is allowed.
_EPS = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request."""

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
    def try_acquire(self, timestamp: float, cost: float = 1.0) -> Decision: ...


def _positive(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return float(value)


def _timestamp(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    if not math.isfinite(value):
        raise ValueError("timestamp must be finite")
    return float(value)


def _check_monotonic(timestamp: float, last: float | None) -> None:
    if last is not None and timestamp < last:
        raise ValueError("timestamps must be non-decreasing")


class TokenBucket:
    """Token bucket starting full, refilling continuously at ``rate_per_s``."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _positive("rate_per_s", rate_per_s)
        self.capacity = _positive("capacity", capacity)
        self._tokens = self.capacity
        self._last: float | None = None

    def try_acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        ts = _timestamp(timestamp)
        cost = _positive("cost", cost)
        if cost > self.capacity:
            raise ValueError("cost must not exceed capacity")
        _check_monotonic(ts, self._last)

        if self._last is not None:
            elapsed = ts - self._last
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate_per_s)
        self._last = ts

        if self._tokens + _EPS >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(ts, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(ts, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter allowing ``limit`` units per ``window_s`` seconds.

    Fixed windows are aligned to multiples of ``window_s``.  The estimated
    usage at time ``t`` is ``previous * (1 - f) + current`` where ``f`` is the
    fraction of the current fixed window already elapsed.
    """

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        self._window: int | None = None
        self._previous = 0.0
        self._current = 0.0
        self._last: float | None = None

    def try_acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        ts = _timestamp(timestamp)
        cost = _positive("cost", cost)
        if cost > self.limit:
            raise ValueError("cost must not exceed limit")
        _check_monotonic(ts, self._last)
        self._last = ts

        self._advance(math.floor(ts / self.window_s))
        start = self._window * self.window_s
        fraction = (ts - start) / self.window_s
        estimate = self._previous * (1.0 - fraction) + self._current

        if estimate + cost <= self.limit + _EPS:
            self._current += cost
            remaining = max(0.0, self.limit - estimate - cost)
            return Decision(ts, True, 0.0, remaining)
        remaining = max(0.0, self.limit - estimate)
        return Decision(ts, False, self._retry_after(ts, start, cost), remaining)

    def _advance(self, window: int) -> None:
        if self._window is None or window > self._window + 1:
            self._previous = 0.0
            self._current = 0.0
        elif window == self._window + 1:
            self._previous = self._current
            self._current = 0.0
        self._window = window

    def _retry_after(self, ts: float, start: float, cost: float) -> float:
        # Still possible within the current window once enough of the
        # previous window's weight has decayed?
        headroom = self.limit - cost - self._current
        if headroom >= 0 and self._previous > 0:
            fraction = 1.0 - headroom / self._previous
            if fraction <= 1.0:
                return max(0.0, start + fraction * self.window_s - ts)
        # Otherwise wait into the next window, where the current count
        # becomes the decaying previous count.
        next_start = start + self.window_s
        fraction = max(0.0, 1.0 - (self.limit - cost) / self._current)
        return next_start + fraction * self.window_s - ts


def simulate(limiter: Limiter, timestamps: Iterable[float], cost: float = 1.0) -> SimulationResult:
    """Replay ``timestamps`` against ``limiter`` and summarize the decisions.

    The whole trace is validated before any request is applied, so an invalid
    trace raises ``ValueError`` without mutating the limiter.
    """
    trace = [_timestamp(ts) for ts in timestamps]
    for previous, current in zip(trace, trace[1:]):
        _check_monotonic(current, previous)
    _positive("cost", cost)

    decisions = tuple(limiter.try_acquire(ts, cost) for ts in trace)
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
