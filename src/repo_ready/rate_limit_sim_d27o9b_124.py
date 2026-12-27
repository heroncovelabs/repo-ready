"""Deterministic rate-limit simulators for API quotas.

Two classic limiters are modelled, both driven purely by explicit float
timestamps (seconds) supplied by the caller, so simulations never consult a
wall clock and always replay identically:

* :class:`TokenBucket` starts full with ``capacity`` tokens and refills
  continuously at ``rate_per_s`` tokens per second, capped at ``capacity``.
* :class:`SlidingWindowCounter` approximates a sliding window of length
  ``window_s`` allowing ``limit`` units.  Windows are aligned to ``start``;
  the estimated usage is the current window's count plus the previous
  window's count weighted by how much of it still overlaps the sliding window.

Each request yields a :class:`Decision` with the allow/deny verdict, the
``retry_after_s`` delay after which the same request would be allowed if no
other requests arrive, and the capacity remaining afterwards.  Denied
requests consume nothing.  :func:`simulate` replays a whole trace and adds
aggregate rejection statistics.

Invalid parameters and timestamps that go backwards raise ``ValueError``
before any state changes, so a bad input never yields an "allowed" verdict.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

# Absolute tolerance for float comparisons, so retrying exactly at
# ``timestamp + retry_after_s`` is allowed despite rounding error.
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
    def request(self, timestamp: float, cost: float = 1.0) -> Decision: ...


def _positive(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return float(value)


def _timestamp(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    if not math.isfinite(value):
        raise ValueError("timestamp must be finite")
    return float(value)


class TokenBucket:
    """Token bucket holding up to ``capacity`` tokens, refilled at ``rate_per_s``."""

    def __init__(self, rate_per_s: float, capacity: float, start: float = 0.0) -> None:
        self.rate_per_s = _positive("rate_per_s", rate_per_s)
        self.capacity = _positive("capacity", capacity)
        self._tokens = self.capacity
        self._last = _timestamp(start)

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        now = _timestamp(timestamp)
        cost = _positive("cost", cost)
        if now < self._last:
            raise ValueError("timestamps must be non-decreasing")
        if cost > self.capacity:
            raise ValueError("cost must not exceed capacity")

        self._tokens = min(self.capacity, self._tokens + (now - self._last) * self.rate_per_s)
        self._last = now
        if self._tokens + _EPS >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter allowing ``limit`` units per ``window_s`` seconds."""

    def __init__(self, limit: float, window_s: float, start: float = 0.0) -> None:
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        self._start = _timestamp(start)
        self._last = self._start
        self._window_index = 0
        self._current = 0.0
        self._previous = 0.0

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        now = _timestamp(timestamp)
        cost = _positive("cost", cost)
        if now < self._last:
            raise ValueError("timestamps must be non-decreasing")
        if cost > self.limit:
            raise ValueError("cost must not exceed limit")

        self._advance(now)
        elapsed = now - self._start - self._window_index * self.window_s
        estimate = self._estimate(elapsed)
        if estimate + cost <= self.limit + _EPS:
            self._current += cost
            return Decision(now, True, 0.0, max(0.0, self.limit - estimate - cost))
        retry_after = self._retry_after(elapsed, cost)
        return Decision(now, False, retry_after, max(0.0, self.limit - estimate))

    def _advance(self, now: float) -> None:
        index = math.floor((now - self._start) / self.window_s)
        if index == self._window_index + 1:
            self._previous = self._current
            self._current = 0.0
        elif index > self._window_index + 1:
            self._previous = 0.0
            self._current = 0.0
        self._window_index = index
        self._last = now

    def _estimate(self, elapsed: float) -> float:
        overlap = 1.0 - elapsed / self.window_s
        return self._previous * overlap + self._current

    def _retry_after(self, elapsed: float, cost: float) -> float:
        # Budget left once the previous window's weight has fully decayed.
        headroom = self.limit - self._current - cost
        if headroom >= 0:
            # Wait inside this window until the previous window's weight decays.
            needed = self.window_s * (1.0 - headroom / self._previous)
            return max(0.0, needed - elapsed)
        # Wait for the next window, where the current count becomes "previous".
        wait = self.window_s - elapsed
        next_headroom = self.limit - cost
        if self._current > next_headroom:
            wait += self.window_s * (1.0 - next_headroom / self._current)
        return wait


def simulate(limiter: Limiter, timestamps: Iterable[float]) -> SimulationResult:
    """Replay ``timestamps`` (one unit per request) through ``limiter``.

    The whole trace is validated before any request is applied, so a
    non-monotonic or non-numeric trace raises ``ValueError`` without
    mutating the limiter.
    """
    trace = [_timestamp(value) for value in timestamps]
    if any(later < earlier for earlier, later in zip(trace, trace[1:])):
        raise ValueError("trace timestamps must be non-decreasing")

    decisions = tuple(limiter.request(now) for now in trace)
    allowed = sum(1 for decision in decisions if decision.allowed)
    rejected = len(decisions) - allowed
    return SimulationResult(
        decisions=decisions,
        total=len(decisions),
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / len(decisions) if decisions else 0.0,
        max_retry_after_s=max((decision.retry_after_s for decision in decisions), default=0.0),
    )
