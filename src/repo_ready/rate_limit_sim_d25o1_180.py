"""Deterministic API-quota rate-limit simulators.

Two limiters are provided, both driven purely by explicit float timestamps (in
seconds) supplied by the caller; nothing here reads a clock, so identical
traces always yield identical decisions:

* ``TokenBucket`` refills ``rate_per_s`` tokens per second up to ``capacity``
  and starts full, so bursts up to ``capacity`` are absorbed.
* ``SlidingWindowCounter`` approximates a sliding window by weighting the
  previous fixed window's count by its remaining overlap with the sliding
  window. Fixed windows are aligned to multiples of ``window_s`` from 0.

Invalid parameters and non-monotonic timestamps fail closed with
``ValueError`` before any limiter state is changed.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

# Absorbs float rounding so e.g. 10 refills of 0.1 tokens count as 1 token.
_EPSILON = 1e-9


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


class Limiter(Protocol):
    def request(self, timestamp: float, cost: float = 1.0) -> Decision: ...


def _finite(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return float(value)


def _positive(name: str, value: object) -> float:
    number = _finite(name, value)
    if number <= 0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return number


class _MonotonicClock:
    """Tracks the last seen timestamp and rejects any that go backwards."""

    def __init__(self) -> None:
        self.last: float | None = None

    def check(self, timestamp: object) -> float:
        now = _finite("timestamp", timestamp)
        if self.last is not None and now < self.last:
            raise ValueError(f"timestamp {now} precedes previous timestamp {self.last}")
        return now


class TokenBucket:
    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _positive("rate_per_s", rate_per_s)
        self.capacity = _positive("capacity", capacity)
        self.tokens = self.capacity
        self._clock = _MonotonicClock()

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        now = self._clock.check(timestamp)
        cost = _positive("cost", cost)
        if cost > self.capacity:
            raise ValueError(f"cost {cost} exceeds capacity {self.capacity}")

        if self._clock.last is not None:
            elapsed = now - self._clock.last
            self.tokens = min(self.capacity, self.tokens + elapsed * self.rate_per_s)
        self._clock.last = now

        if self.tokens + _EPSILON >= cost:
            self.tokens = max(0.0, self.tokens - cost)
            return Decision(now, True, 0.0, self.tokens)
        retry_after_s = (cost - self.tokens) / self.rate_per_s
        return Decision(now, False, retry_after_s, self.tokens)


class SlidingWindowCounter:
    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        self._clock = _MonotonicClock()
        self._window_index = 0
        self._current = 0.0
        self._previous = 0.0

    def _advance(self, now: float) -> None:
        index = math.floor(now / self.window_s)
        if self._clock.last is None or index > self._window_index + 1:
            self._previous = 0.0
            self._current = 0.0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0.0
        self._window_index = index
        self._clock.last = now

    def _previous_weight(self, now: float) -> float:
        elapsed = now - self._window_index * self.window_s
        return max(0.0, 1.0 - elapsed / self.window_s)

    def _retry_after(self, now: float, cost: float) -> float:
        window_start = self._window_index * self.window_s
        room = self.limit - self._current - cost
        if room >= 0:
            # Waiting within this window: the previous count decays linearly.
            wait_until = window_start + self.window_s * (1.0 - room / self._previous)
        else:
            # The current count becomes the decaying "previous" next window.
            next_start = window_start + self.window_s
            room = self.limit - cost
            wait_until = next_start + self.window_s * max(0.0, 1.0 - room / self._current)
        return max(0.0, wait_until - now)

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        now = self._clock.check(timestamp)
        cost = _positive("cost", cost)
        if cost > self.limit:
            raise ValueError(f"cost {cost} exceeds limit {self.limit}")

        self._advance(now)
        estimate = self._previous * self._previous_weight(now) + self._current
        if estimate + cost <= self.limit + _EPSILON:
            self._current += cost
            return Decision(now, True, 0.0, max(0.0, self.limit - estimate - cost))
        return Decision(
            now, False, self._retry_after(now, cost), max(0.0, self.limit - estimate)
        )


def simulate(limiter: Limiter, trace: Iterable[float], cost: float = 1.0) -> SimulationResult:
    """Feed a non-decreasing timestamp trace through ``limiter``.

    The whole trace is validated before the first request so an invalid trace
    leaves the limiter untouched.
    """
    timestamps = [_finite("timestamp", t) for t in trace]
    for earlier, later in zip(timestamps, timestamps[1:]):
        if later < earlier:
            raise ValueError(f"trace is not monotonic: {later} follows {earlier}")
    _positive("cost", cost)

    decisions = tuple(limiter.request(t, cost) for t in timestamps)
    allowed = sum(d.allowed for d in decisions)
    rejected = len(decisions) - allowed
    return SimulationResult(
        decisions=decisions,
        total=len(decisions),
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / len(decisions) if decisions else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
