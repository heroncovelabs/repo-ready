"""Deterministic rate-limit simulators for API quotas.

Two classic limiters are modelled:

* :class:`TokenBucket` holds up to ``capacity`` tokens and refills
  continuously at ``refill_rate_per_s``.  A full bucket absorbs a burst of
  ``capacity`` requests at once.
* :class:`SlidingWindowCounter` approximates a sliding window by weighting the
  previous fixed window's count by how much of it still overlaps the sliding
  window, plus the current fixed window's count.  Windows are aligned to
  timestamp ``0.0``.

Both limiters are driven solely by explicit float timestamps supplied by the
caller (seconds on any monotonic clock); they never read the wall clock, so a
trace always replays to the same decisions.  :func:`simulate` runs a whole
trace and aggregates rejection statistics.

Invalid input fails closed: non-positive or non-finite rates, capacities and
costs, and timestamps that go backwards all raise :class:`ValueError` before
any limiter state changes.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

# Tolerance absorbing float rounding so that waiting exactly ``retry_after_s``
# is always enough for the retried request to be allowed.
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
    last_timestamp: float | None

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
        raise ValueError("timestamps must be non-decreasing")
    return float(value)


def _cost(value: float, limit: float) -> float:
    cost = _positive("cost", value)
    if cost > limit:
        raise ValueError("cost must not exceed the limiter capacity")
    return cost


class TokenBucket:
    """Token-bucket limiter that starts full at its first request."""

    def __init__(self, capacity: float, refill_rate_per_s: float) -> None:
        self.capacity = _positive("capacity", capacity)
        self.refill_rate_per_s = _positive("refill_rate_per_s", refill_rate_per_s)
        self.tokens = self.capacity
        self.last_timestamp: float | None = None

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        now = _timestamp(timestamp, self.last_timestamp)
        cost = _cost(cost, self.capacity)
        if self.last_timestamp is not None:
            refill = (now - self.last_timestamp) * self.refill_rate_per_s
            self.tokens = min(self.capacity, self.tokens + refill)
        self.last_timestamp = now

        if self.tokens + _EPS >= cost:
            self.tokens = max(0.0, self.tokens - cost)
            return Decision(now, True, 0.0, self.tokens)
        retry_after = (cost - self.tokens) / self.refill_rate_per_s
        return Decision(now, False, retry_after, self.tokens)


class SlidingWindowCounter:
    """Sliding-window-counter limiter allowing ``limit`` units per ``window_s``."""

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        self.window_index: int | None = None
        self.current_count = 0.0
        self.previous_count = 0.0
        self.last_timestamp: float | None = None

    def _advance(self, now: float) -> None:
        index = math.floor(now / self.window_s)
        if self.window_index is None or index > self.window_index + 1:
            self.previous_count = 0.0
            self.current_count = 0.0
        elif index == self.window_index + 1:
            self.previous_count = self.current_count
            self.current_count = 0.0
        self.window_index = index

    def _estimate(self, now: float) -> float:
        assert self.window_index is not None
        fraction = now / self.window_s - self.window_index
        return self.previous_count * (1.0 - fraction) + self.current_count

    def _retry_after(self, now: float, cost: float) -> float:
        assert self.window_index is not None
        # Within the current window the previous window's weight decays; wait
        # for it to decay enough if the current count alone leaves room.
        if self.previous_count > 0 and self.current_count + cost <= self.limit + _EPS:
            fraction = 1.0 - (self.limit - self.current_count - cost) / self.previous_count
            return max(0.0, (self.window_index + fraction) * self.window_s - now)
        # Otherwise the current count becomes the decaying previous window.
        fraction = max(0.0, 1.0 - (self.limit - cost) / self.current_count)
        return (self.window_index + 1 + fraction) * self.window_s - now

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        now = _timestamp(timestamp, self.last_timestamp)
        cost = _cost(cost, self.limit)
        self._advance(now)
        self.last_timestamp = now

        estimate = self._estimate(now)
        if estimate + cost <= self.limit + _EPS:
            self.current_count += cost
            remaining = max(0.0, self.limit - estimate - cost)
            return Decision(now, True, 0.0, remaining)
        remaining = max(0.0, self.limit - estimate)
        return Decision(now, False, self._retry_after(now, cost), remaining)


def simulate(limiter: Limiter, trace: Iterable[float], cost: float = 1.0) -> SimulationResult:
    """Replay request ``trace`` timestamps through ``limiter``.

    The whole trace is validated before the limiter is touched, so an invalid
    trace leaves the limiter state unchanged.
    """
    timestamps: list[float] = []
    last = limiter.last_timestamp
    for value in trace:
        last = _timestamp(value, last)
        timestamps.append(last)

    decisions = tuple(limiter.request(ts, cost) for ts in timestamps)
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
