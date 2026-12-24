"""Deterministic token-bucket and sliding-window-counter rate-limit simulators.

Both limiters are driven purely by caller-supplied float timestamps (seconds),
never by the wall clock, so a trace always produces the same decisions.
Invalid parameters and non-monotonic timestamps fail closed with ``ValueError``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Decision:
    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


class RateLimiter(Protocol):
    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision: ...


def _positive(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return float(value)


def _timestamp(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"timestamp must be a number, got {value!r}")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"timestamp must be a non-negative finite number, got {value!r}")
    return float(value)


class _MonotonicClock:
    """Tracks the last seen timestamp and rejects any that go backwards."""

    def __init__(self) -> None:
        self._last: float | None = None

    def advance(self, timestamp: float) -> float:
        now = _timestamp(timestamp)
        if self._last is not None and now < self._last:
            raise ValueError(f"timestamp {now} precedes previous timestamp {self._last}")
        self._last = now
        return now


class TokenBucket:
    """Bucket holding up to ``capacity`` tokens, refilled at ``rate_per_s``.

    The bucket starts full, so bursts of up to ``capacity`` are absorbed.
    """

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _positive("rate_per_s", rate_per_s)
        self.capacity = _positive("capacity", capacity)
        self._tokens = self.capacity
        self._last_refill: float | None = None
        self._clock = _MonotonicClock()

    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        now = self._clock.advance(timestamp)
        cost = _positive("cost", cost)
        if cost > self.capacity:
            raise ValueError(f"cost {cost} exceeds capacity {self.capacity}")
        if self._last_refill is not None:
            elapsed = now - self._last_refill
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate_per_s)
        self._last_refill = now

        if self._tokens >= cost:
            self._tokens -= cost
            return Decision(now, True, 0.0, self._tokens)
        retry_after_s = (cost - self._tokens) / self.rate_per_s
        return Decision(now, False, retry_after_s, self._tokens)


class SlidingWindowCounter:
    """Approximate sliding window allowing ``limit`` units per ``window_s``.

    Windows are aligned to multiples of ``window_s``. The estimated usage is the
    current window's count plus the previous window's count weighted by the
    fraction of the previous window still covered by the sliding window.
    """

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        self._window_index: int | None = None
        self._current = 0.0
        self._previous = 0.0
        self._clock = _MonotonicClock()

    def _roll(self, now: float) -> None:
        index = math.floor(now / self.window_s)
        if self._window_index is None or index - self._window_index > 1:
            self._previous = 0.0
            self._current = 0.0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0.0
        self._window_index = index

    def _retry_after(self, now: float, cost: float) -> float:
        window_start = self._window_index * self.window_s
        headroom = self.limit - self._current - cost
        if headroom >= 0:
            # The previous window's weight must decay until it fits the headroom.
            ready_at = window_start + self.window_s * (1.0 - headroom / self._previous)
        else:
            # Wait for the next window, where the current count becomes the previous one.
            next_start = window_start + self.window_s
            headroom = self.limit - cost
            ready_at = next_start
            if self._current > headroom:
                ready_at += self.window_s * (1.0 - headroom / self._current)
        return max(0.0, ready_at - now)

    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        now = self._clock.advance(timestamp)
        cost = _positive("cost", cost)
        if cost > self.limit:
            raise ValueError(f"cost {cost} exceeds limit {self.limit}")
        self._roll(now)

        elapsed_fraction = (now - self._window_index * self.window_s) / self.window_s
        estimated = self._previous * (1.0 - elapsed_fraction) + self._current
        if estimated + cost <= self.limit:
            self._current += cost
            return Decision(now, True, 0.0, max(0.0, self.limit - estimated - cost))
        return Decision(now, False, self._retry_after(now, cost), max(0.0, self.limit - estimated))


def simulate(limiter: RateLimiter, trace: Iterable[float], cost: float = 1.0) -> SimulationResult:
    """Run every timestamp in ``trace`` through ``limiter`` and aggregate the outcome.

    The whole trace is validated before any request is applied, so an invalid
    trace leaves the limiter untouched.
    """
    timestamps = list(trace)
    trace_clock = _MonotonicClock()
    for timestamp in timestamps:
        trace_clock.advance(timestamp)
    _positive("cost", cost)

    decisions = tuple(limiter.acquire(timestamp, cost) for timestamp in timestamps)
    allowed = sum(1 for decision in decisions if decision.allowed)
    total = len(decisions)
    rejected = total - allowed
    return SimulationResult(
        decisions=decisions,
        total=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / total if total else 0.0,
        max_retry_after_s=max((decision.retry_after_s for decision in decisions), default=0.0),
    )
