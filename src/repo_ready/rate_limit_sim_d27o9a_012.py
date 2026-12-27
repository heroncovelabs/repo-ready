"""Deterministic token-bucket and sliding-window-counter rate-limit simulators.

Both limiters are driven exclusively by caller-supplied float timestamps in
seconds; they never read a wall clock, so replaying the same trace always
yields the same decisions. Every request costs exactly one unit of quota.
Invalid parameters and non-monotonic timestamps fail closed with ValueError.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

# Absorbs float rounding in refill arithmetic, e.g. (0.3 - 0.2) * 10 < 1.0.
_EPS = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of one request: retry_after_s is 0.0 whenever allowed."""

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

    @property
    def rejection_rate(self) -> float:
        return self.rejected / self.total if self.total else 0.0


class Limiter(Protocol):
    def acquire(self, timestamp: float) -> Decision: ...


def _positive(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite, got {value!r}")
    return float(value)


def _timestamp(value: float, previous: float | None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"timestamp must be a number, got {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"timestamp must be finite, got {value!r}")
    if previous is not None and value < previous:
        raise ValueError(f"timestamp {value!r} precedes previous timestamp {previous!r}")
    return float(value)


class TokenBucket:
    """Bucket of `capacity` tokens refilled continuously at `rate_per_s`.

    The bucket starts full, so a burst of up to `capacity` requests at one
    instant is absorbed before requests are throttled to the refill rate.
    """

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _positive("rate_per_s", rate_per_s)
        self.capacity = _positive("capacity", capacity)
        if self.capacity < 1:
            raise ValueError(f"capacity must hold at least one token, got {capacity!r}")
        self._tokens = self.capacity
        self._last: float | None = None

    def acquire(self, timestamp: float) -> Decision:
        now = _timestamp(timestamp, self._last)
        if self._last is not None:
            refill = (now - self._last) * self.rate_per_s
            self._tokens = min(self.capacity, self._tokens + refill)
        self._last = now
        if self._tokens + _EPS >= 1:
            self._tokens = max(0.0, self._tokens - 1)
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (1 - self._tokens) / self.rate_per_s
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Approximate sliding window of `window_s` seconds allowing `limit` requests.

    Windows are aligned to multiples of `window_s`. The estimated load at time
    t is the current window's count plus the previous window's count weighted
    by the fraction of the previous window still inside the sliding range.
    """

    def __init__(self, limit: int, window_s: float) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError(f"limit must be a positive integer, got {limit!r}")
        self.limit = limit
        self.window_s = _positive("window_s", window_s)
        self._index: int | None = None
        self._previous = 0
        self._current = 0
        self._last: float | None = None

    def _roll(self, now: float) -> None:
        index = math.floor(now / self.window_s)
        if self._index is None or index > self._index + 1:
            self._previous, self._current = 0, 0
        elif index == self._index + 1:
            self._previous, self._current = self._current, 0
        self._index = index

    def acquire(self, timestamp: float) -> Decision:
        now = _timestamp(timestamp, self._last)
        self._last = now
        self._roll(now)
        window_start = self._index * self.window_s
        weight = 1 - (now - window_start) / self.window_s
        estimate = self._previous * weight + self._current
        if estimate + 1 <= self.limit + _EPS:
            self._current += 1
            remaining = max(0.0, self.limit - estimate - 1)
            return Decision(now, True, 0.0, remaining)
        if self._current + 1 <= self.limit:
            # The previous window's weight alone must decay far enough.
            fraction = 1 - (self.limit - self._current - 1) / self._previous
            allowed_at = window_start + self.window_s * fraction
        else:
            # Wait for the next window, where the current count becomes the decaying one.
            fraction = 1 - (self.limit - 1) / self._current
            allowed_at = window_start + self.window_s * (1 + fraction)
        remaining = max(0.0, self.limit - estimate)
        return Decision(now, False, max(0.0, allowed_at - now), remaining)


def simulate(limiter: Limiter, timestamps: Iterable[float]) -> SimulationResult:
    """Replay a request trace through `limiter`.

    The whole trace is validated before any request is applied, so an invalid
    trace raises ValueError without mutating the limiter.
    """
    trace: list[float] = []
    previous: float | None = None
    for value in timestamps:
        previous = _timestamp(value, previous)
        trace.append(previous)
    decisions = tuple(limiter.acquire(t) for t in trace)
    allowed = sum(1 for d in decisions if d.allowed)
    return SimulationResult(decisions, len(decisions), allowed, len(decisions) - allowed)
