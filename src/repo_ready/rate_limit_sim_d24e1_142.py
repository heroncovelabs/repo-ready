"""Deterministic rate-limit simulators for API quotas.

Two classic limiters are modelled, both driven purely by caller-supplied float
timestamps (seconds) so simulations are reproducible and never read a clock:

* :class:`TokenBucket` refills ``rate_per_s`` tokens per second up to
  ``capacity`` and spends ``cost`` tokens per admitted request, so bursts up to
  ``capacity`` are absorbed immediately.
* :class:`SlidingWindowCounter` keeps request counts for the current and the
  previous fixed window and estimates the sliding-window load by weighting the
  previous count by how much of it still overlaps the sliding window.

:func:`simulate` replays a trace of timestamps through a limiter and returns
per-request decisions plus aggregate rejection statistics.  Invalid parameters,
non-finite timestamps and timestamps that go backwards raise ``ValueError``
before any state is changed.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

# Tolerance for float rounding so a request retried exactly after
# ``retry_after_s`` is admitted.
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
    """Per-request decisions and aggregate statistics for a replayed trace."""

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


def _timestamp(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    if not math.isfinite(value):
        raise ValueError("timestamp must be finite")
    return float(value)


def _next_timestamp(value: float, last: float | None) -> float:
    timestamp = _timestamp(value)
    if last is not None and timestamp < last:
        raise ValueError("timestamps must be non-decreasing")
    return timestamp


class TokenBucket:
    """Token bucket starting full with ``capacity`` tokens."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _positive("rate_per_s", rate_per_s)
        self.capacity = _positive("capacity", capacity)
        self._tokens = self.capacity
        self._last: float | None = None

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        timestamp = _next_timestamp(timestamp, self._last)
        cost = _positive("cost", cost)
        if cost > self.capacity:
            raise ValueError("cost must not exceed capacity")

        if self._last is not None:
            refill = (timestamp - self._last) * self.rate_per_s
            self._tokens = min(self.capacity, self._tokens + refill)
        self._last = timestamp

        if self._tokens + _EPSILON >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(timestamp, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(timestamp, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter admitting ``limit`` units per ``window_s``.

    Windows are aligned to multiples of ``window_s``.  The estimated load at
    time ``t`` is ``previous * (window_s - elapsed) / window_s + current``,
    where ``elapsed`` is the time since the current window started.
    """

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        self._last: float | None = None
        self._window_index: int | None = None
        self._previous = 0.0
        self._current = 0.0

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        timestamp = _next_timestamp(timestamp, self._last)
        cost = _positive("cost", cost)
        if cost > self.limit:
            raise ValueError("cost must not exceed limit")
        self._last = timestamp

        index = math.floor(timestamp / self.window_s)
        if self._window_index is None or index > self._window_index + 1:
            self._previous, self._current = 0.0, 0.0
        elif index == self._window_index + 1:
            self._previous, self._current = self._current, 0.0
        self._window_index = index

        window_start = index * self.window_s
        estimate = self._estimate(timestamp - window_start)
        if estimate + cost <= self.limit + _EPSILON:
            self._current += cost
            remaining = max(0.0, self.limit - estimate - cost)
            return Decision(timestamp, True, 0.0, remaining)
        retry_after = max(0.0, self._admit_time(window_start, cost) - timestamp)
        return Decision(timestamp, False, retry_after, max(0.0, self.limit - estimate))

    def _estimate(self, elapsed: float) -> float:
        weight = (self.window_s - elapsed) / self.window_s
        return self._previous * weight + self._current

    def _admit_time(self, window_start: float, cost: float) -> float:
        """Earliest time at which a request of ``cost`` would be admitted."""
        headroom = self.limit - self._current - cost
        if headroom >= 0:
            # Fits in this window once enough of the previous window decays.
            return window_start + self.window_s * (1 - headroom / self._previous)
        # The current window is full: wait for its count to decay in the next.
        next_start = window_start + self.window_s
        fraction = max(0.0, 1 - (self.limit - cost) / self._current)
        return next_start + self.window_s * fraction


def simulate(limiter: Limiter, timestamps: Iterable[float], cost: float = 1.0) -> SimulationResult:
    """Replay ``timestamps`` through ``limiter`` and summarise the outcome.

    The whole trace is validated before the limiter sees any request, so an
    invalid trace leaves the limiter untouched.
    """
    _positive("cost", cost)
    trace = [_timestamp(value) for value in timestamps]
    if any(later < earlier for earlier, later in zip(trace, trace[1:])):
        raise ValueError("timestamps must be non-decreasing")

    decisions = tuple(limiter.request(timestamp, cost) for timestamp in trace)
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
