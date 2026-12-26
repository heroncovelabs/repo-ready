"""Deterministic token-bucket and sliding-window-counter rate-limit simulators.

Both limiters are driven entirely by explicit float timestamps (seconds) passed
by the caller; nothing reads the wall clock, so a trace always replays to the
same decisions.

* :class:`TokenBucket` starts full with ``capacity`` tokens and refills
  continuously at ``rate_per_s`` tokens per second, never exceeding capacity.
* :class:`SlidingWindowCounter` uses fixed windows of ``window_s`` seconds
  aligned to ``t = 0`` and estimates the sliding count as
  ``previous * (1 - elapsed / window_s) + current``.

Each call to ``acquire`` returns a :class:`Decision` with the allow/deny
verdict, the seconds to wait before an identical request would be allowed
(``retry_after_s``, ``0.0`` when allowed) and the capacity remaining after the
decision.  :func:`simulate` replays a whole trace and aggregates rejection
statistics.  Invalid parameters, non-finite or decreasing timestamps fail
closed with :class:`ValueError`.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

# Absolute tolerance for float comparisons so that exact refill points
# (e.g. ``retry_after_s`` later) are not denied by rounding noise.
EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of one request against a limiter."""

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
    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision: ...


def _positive_finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return number


def _timestamp(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("timestamp must be finite")
    return number


class _ClockedLimiter:
    """Shared timestamp and cost validation for the limiters."""

    def __init__(self, capacity: float) -> None:
        self._capacity = capacity
        self._last_timestamp: float | None = None

    def _advance_clock(self, timestamp: object, cost: object) -> tuple[float, float]:
        now = _timestamp(timestamp)
        if self._last_timestamp is not None and now < self._last_timestamp:
            raise ValueError("timestamps must be non-decreasing")
        amount = _positive_finite(cost, "cost")
        if amount > self._capacity:
            raise ValueError("cost must not exceed the limiter capacity")
        self._last_timestamp = now
        return now, amount


class TokenBucket(_ClockedLimiter):
    """Token bucket holding up to ``capacity`` tokens, refilled continuously."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _positive_finite(rate_per_s, "rate_per_s")
        self.capacity = _positive_finite(capacity, "capacity")
        super().__init__(self.capacity)
        self._tokens = self.capacity

    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        previous = self._last_timestamp
        now, amount = self._advance_clock(timestamp, cost)
        if previous is not None:
            refill = (now - previous) * self.rate_per_s
            self._tokens = min(self.capacity, self._tokens + refill)

        if self._tokens + EPSILON >= amount:
            self._tokens = max(0.0, self._tokens - amount)
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (amount - self._tokens) / self.rate_per_s
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter(_ClockedLimiter):
    """Sliding-window counter allowing ``limit`` units per ``window_s`` seconds."""

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _positive_finite(limit, "limit")
        self.window_s = _positive_finite(window_s, "window_s")
        super().__init__(self.limit)
        self._window_index: int | None = None
        self._previous = 0.0
        self._current = 0.0

    def _roll_windows(self, now: float) -> None:
        index = math.floor(now / self.window_s)
        if self._window_index is not None and index == self._window_index + 1:
            self._previous, self._current = self._current, 0.0
        elif index != self._window_index:
            self._previous, self._current = 0.0, 0.0
        self._window_index = index

    def _estimate(self, elapsed: float) -> float:
        weight = 1.0 - elapsed / self.window_s
        return self._previous * weight + self._current

    def _retry_after(self, elapsed: float, amount: float) -> float:
        budget = self.limit - amount
        if self._current <= budget:
            # The previous window's weight decays enough within this window.
            target = self.window_s * (1.0 - (budget - self._current) / self._previous)
            return max(0.0, target - elapsed)
        # Wait into the next window, where the current count becomes "previous".
        target = self.window_s * (1.0 - budget / self._current)
        return self.window_s - elapsed + target

    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        now, amount = self._advance_clock(timestamp, cost)
        self._roll_windows(now)
        elapsed = now - self._window_index * self.window_s
        estimate = self._estimate(elapsed)

        if estimate + amount <= self.limit + EPSILON:
            self._current += amount
            remaining = max(0.0, self.limit - estimate - amount)
            return Decision(now, True, 0.0, remaining)
        remaining = max(0.0, self.limit - estimate)
        return Decision(now, False, self._retry_after(elapsed, amount), remaining)


def simulate(limiter: Limiter, trace: Iterable[float], cost: float = 1.0) -> SimulationResult:
    """Replay request ``trace`` timestamps against ``limiter``.

    The whole trace is validated as non-decreasing before any request is
    applied, so an invalid trace leaves the limiter untouched.
    """
    timestamps = [_timestamp(value) for value in trace]
    if any(later < earlier for earlier, later in zip(timestamps, timestamps[1:])):
        raise ValueError("trace timestamps must be non-decreasing")

    decisions = tuple(limiter.acquire(timestamp, cost) for timestamp in timestamps)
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
