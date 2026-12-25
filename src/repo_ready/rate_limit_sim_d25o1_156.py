"""Deterministic rate-limit simulators for API quotas.

Two classic limiters are modelled, both driven purely by caller-supplied float
timestamps (seconds) so that simulations are reproducible and never consult a
wall clock:

* :class:`TokenBucket` refills ``rate_per_s`` tokens per second up to
  ``capacity`` and lets bursts of up to ``capacity`` requests through at once.
* :class:`SlidingWindowCounter` approximates a sliding window of ``window_s``
  seconds by weighting the previous fixed window's count by how much of it
  still overlaps the sliding window.

Each request yields a :class:`Decision` with the allow/deny outcome, the
``retry_after_s`` delay after which the same request would be allowed (``0.0``
when allowed) and the remaining quota.  :func:`simulate` replays a whole trace
and aggregates rejection statistics.

Invalid parameters and non-monotonic timestamps fail closed with
``ValueError`` before any limiter state is changed.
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
    """Outcome of a single request."""

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions and aggregate rejection statistics for a trace."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


class Limiter(Protocol):
    def request(self, timestamp: float, cost: float = 1.0) -> Decision: ...

    def check_timestamp(self, timestamp: float) -> float: ...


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


class _MonotonicClock:
    """Tracks the last seen timestamp and rejects moves backwards in time."""

    def __init__(self) -> None:
        self._last: float | None = None

    def check_timestamp(self, timestamp: float) -> float:
        """Validate ``timestamp`` without recording it."""
        value = _timestamp(timestamp)
        if self._last is not None and value < self._last:
            raise ValueError("timestamps must be non-decreasing")
        return value


class TokenBucket(_MonotonicClock):
    """Token bucket holding up to ``capacity`` tokens, refilled continuously."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        super().__init__()
        self.rate_per_s = _positive("rate_per_s", rate_per_s)
        self.capacity = _positive("capacity", capacity)
        self._tokens = self.capacity

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        now = self.check_timestamp(timestamp)
        cost = _positive("cost", cost)
        if cost > self.capacity:
            raise ValueError("cost must not exceed capacity")
        if self._last is not None:
            refill = (now - self._last) * self.rate_per_s
            self._tokens = min(self.capacity, self._tokens + refill)
        self._last = now

        if self._tokens + _EPSILON >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter(_MonotonicClock):
    """Sliding-window counter allowing ``limit`` units per ``window_s`` seconds.

    Fixed windows are aligned to multiples of ``window_s`` from time zero.  The
    estimated usage at time ``t`` is ``current + previous * (1 - f)`` where
    ``f`` is the elapsed fraction of the current fixed window.
    """

    def __init__(self, limit: float, window_s: float) -> None:
        super().__init__()
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        self._window_index: int | None = None
        self._current = 0.0
        self._previous = 0.0

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        now = self.check_timestamp(timestamp)
        cost = _positive("cost", cost)
        if cost > self.limit:
            raise ValueError("cost must not exceed limit")
        self._advance(now)
        self._last = now

        window_start = self._window_index * self.window_s
        weight = 1.0 - (now - window_start) / self.window_s
        estimate = self._current + self._previous * weight
        if estimate + cost <= self.limit + _EPSILON:
            self._current += cost
            remaining = max(0.0, self.limit - estimate - cost)
            return Decision(now, True, 0.0, remaining)
        retry_after = self._retry_at(window_start, cost) - now
        return Decision(now, False, retry_after, max(0.0, self.limit - estimate))

    def _advance(self, now: float) -> None:
        index = math.floor(now / self.window_s)
        if self._window_index is None or index > self._window_index + 1:
            self._previous = 0.0
            self._current = 0.0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0.0
        self._window_index = index

    def _retry_at(self, window_start: float, cost: float) -> float:
        """Earliest time at which a request of ``cost`` would be allowed."""
        room = self.limit - cost - self._current
        if room >= 0:
            # Wait inside the current window for the previous count to decay.
            weight = room / self._previous
            return window_start + self.window_s * (1.0 - weight)
        # The current count alone is too high: it becomes the previous count
        # of the next window and must decay there.
        weight = min(1.0, (self.limit - cost) / self._current)
        return window_start + self.window_s * (2.0 - weight)


def simulate(limiter: Limiter, trace: Iterable[float], cost: float = 1.0) -> SimulationResult:
    """Replay request ``trace`` (timestamps in seconds) through ``limiter``.

    The whole trace is validated before any request is applied, so an
    invalid trace leaves the limiter untouched.
    """
    timestamps = [limiter.check_timestamp(value) for value in trace]
    if any(later < earlier for earlier, later in zip(timestamps, timestamps[1:])):
        raise ValueError("trace timestamps must be non-decreasing")
    _positive("cost", cost)

    decisions = tuple(limiter.request(timestamp, cost) for timestamp in timestamps)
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
