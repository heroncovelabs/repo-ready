"""Deterministic token-bucket and sliding-window-counter rate-limit simulators.

Both limiters are driven entirely by explicit float timestamps (seconds) passed
by the caller; nothing here reads the wall clock, so a given trace always
produces the same decisions.  This makes them suitable for modelling API
quotas offline: feed a bursty request trace to :func:`simulate` and inspect the
per-request allow/deny decisions, ``retry_after_s`` hints, remaining capacity
and aggregate rejection statistics.

Invalid configuration or trace input fails closed with ``ValueError``:
rates, capacities, limits and windows must be finite and positive, request
costs must be positive and never exceed the limiter's capacity, and timestamps
must be finite and non-decreasing.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

# Tolerance for float rounding so that retrying exactly at ``retry_after_s``
# is admitted rather than denied by a last-bit error.
_EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request.

    ``retry_after_s`` is ``0.0`` for allowed requests; for denied requests it is
    the delay after which the same request would be admitted if no other
    requests arrive.  ``remaining`` is the capacity left after the decision.
    """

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


class Limiter(Protocol):
    def try_acquire(self, timestamp: float, cost: float = 1.0) -> Decision: ...


class TokenBucket:
    """Token bucket holding up to ``capacity`` tokens refilled continuously.

    The bucket starts full, so bursts up to ``capacity`` are absorbed
    immediately; afterwards tokens accrue at ``refill_rate_per_s``.
    """

    def __init__(self, capacity: float, refill_rate_per_s: float) -> None:
        self.capacity = _positive("capacity", capacity)
        self.refill_rate_per_s = _positive("refill_rate_per_s", refill_rate_per_s)
        self._tokens = self.capacity
        self._last: float | None = None

    def try_acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        cost = _cost(cost, self.capacity)
        timestamp = _advance(timestamp, self._last)
        if self._last is not None:
            elapsed = timestamp - self._last
            self._tokens = min(self.capacity, self._tokens + elapsed * self.refill_rate_per_s)
        self._last = timestamp

        if self._tokens + _EPSILON >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(timestamp, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.refill_rate_per_s
        return Decision(timestamp, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter admitting about ``limit`` units per ``window_s``.

    Windows are aligned to multiples of ``window_s``.  The usage estimate is
    the current window's count plus the previous window's count weighted by
    the fraction of the previous window still covered by the sliding window.
    """

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        self._window_start: float | None = None
        self._current = 0.0
        self._previous = 0.0
        self._last: float | None = None

    def try_acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        cost = _cost(cost, self.limit)
        timestamp = _advance(timestamp, self._last)
        self._last = timestamp
        self._roll(timestamp)

        estimate = self._estimate(timestamp)
        if estimate + cost <= self.limit + _EPSILON:
            self._current += cost
            remaining = max(0.0, self.limit - (estimate + cost))
            return Decision(timestamp, True, 0.0, remaining)
        remaining = max(0.0, self.limit - estimate)
        return Decision(timestamp, False, self._retry_after(timestamp, cost), remaining)

    def _roll(self, timestamp: float) -> None:
        start = math.floor(timestamp / self.window_s) * self.window_s
        if self._window_start is None:
            self._window_start = start
            return
        windows_passed = round((start - self._window_start) / self.window_s)
        if windows_passed == 1:
            self._previous, self._current = self._current, 0.0
        elif windows_passed > 1:
            self._previous, self._current = 0.0, 0.0
        self._window_start = start

    def _estimate(self, timestamp: float) -> float:
        assert self._window_start is not None
        overlap = 1.0 - (timestamp - self._window_start) / self.window_s
        return self._current + self._previous * overlap

    def _retry_after(self, timestamp: float, cost: float) -> float:
        assert self._window_start is not None
        # Within the current window the estimate decays linearly as the
        # previous window's weight shrinks.
        headroom = self.limit - self._current - cost
        if headroom >= 0.0 and self._previous > 0.0:
            offset = self.window_s * (1.0 - headroom / self._previous)
            return max(0.0, self._window_start + offset - timestamp)
        # Otherwise wait for the next window, where the current count becomes
        # the decaying previous count.
        next_start = self._window_start + self.window_s
        headroom = self.limit - cost
        offset = 0.0
        if self._current > headroom:
            offset = self.window_s * (1.0 - headroom / self._current)
        return next_start + offset - timestamp


def simulate(limiter: Limiter, trace: Iterable[float], cost: float = 1.0) -> SimulationResult:
    """Run every timestamp in ``trace`` through ``limiter`` in order.

    The whole trace is validated before any request is applied, so an invalid
    trace leaves the limiter untouched.
    """
    timestamps = list(trace)
    previous: float | None = None
    for timestamp in timestamps:
        previous = _advance(timestamp, previous)

    decisions = tuple(limiter.try_acquire(timestamp, cost) for timestamp in timestamps)
    allowed = sum(1 for decision in decisions if decision.allowed)
    total = len(decisions)
    rejected = total - allowed
    return SimulationResult(
        decisions=decisions,
        total=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / total if total else 0.0,
    )


def _number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _positive(name: str, value: object) -> float:
    number = _number(name, value)
    if number <= 0.0:
        raise ValueError(f"{name} must be positive")
    return number


def _cost(value: object, capacity: float) -> float:
    cost = _positive("cost", value)
    if cost > capacity:
        raise ValueError("cost must not exceed limiter capacity")
    return cost


def _advance(value: object, last: float | None) -> float:
    timestamp = _number("timestamp", value)
    if last is not None and timestamp < last:
        raise ValueError("timestamps must be non-decreasing")
    return timestamp
