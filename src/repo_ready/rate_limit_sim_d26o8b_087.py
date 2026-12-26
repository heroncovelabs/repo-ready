"""Deterministic token-bucket and sliding-window-counter rate-limit simulators.

Both limiters are driven entirely by caller-supplied float timestamps (in
seconds); nothing here reads the wall clock, so a trace always produces the
same decisions.  ``simulate`` replays a request trace through a limiter and
returns per-request decisions plus aggregate rejection statistics.

Invalid parameters (non-positive or non-finite rates, capacities, limits,
windows or costs) and traces whose timestamps go backwards raise
``ValueError`` before any limiter state is changed.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

# Tolerance absorbing float drift, e.g. (0.3 - 0.2) * 10 == 0.9999999999999998.
_EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of one request: whether it was allowed and when to retry."""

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
    def attempt(self, timestamp: float, cost: float = 1.0) -> Decision: ...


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
    """Token bucket holding up to ``capacity`` tokens, refilled at ``rate_per_s``.

    The bucket starts full; each allowed request consumes ``cost`` tokens.
    """

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _positive("rate_per_s", rate_per_s)
        self.capacity = _positive("capacity", capacity)
        self.tokens = self.capacity
        self._last: float | None = None

    def attempt(self, timestamp: float, cost: float = 1.0) -> Decision:
        now = _timestamp(timestamp)
        cost = _positive("cost", cost)
        if cost > self.capacity:
            raise ValueError("cost must not exceed capacity")
        if self._last is not None and now < self._last:
            raise ValueError("timestamps must be non-decreasing")

        if self._last is not None:
            elapsed = now - self._last
            self.tokens = min(self.capacity, self.tokens + elapsed * self.rate_per_s)
        self._last = now

        if self.tokens + _EPSILON >= cost:
            self.tokens = max(0.0, self.tokens - cost)
            return Decision(now, True, 0.0, self.tokens)
        retry_after = (cost - self.tokens) / self.rate_per_s
        return Decision(now, False, retry_after, self.tokens)


class SlidingWindowCounter:
    """Sliding-window counter allowing about ``limit`` units per ``window_s``.

    Time is divided into fixed windows aligned at multiples of ``window_s``.
    The estimated usage at time ``t`` is the previous window's count weighted
    by the fraction of it still inside the sliding window, plus the current
    window's count.
    """

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        self._window_index: int | None = None
        self._previous = 0.0
        self._current = 0.0
        self._last: float | None = None

    def attempt(self, timestamp: float, cost: float = 1.0) -> Decision:
        now = _timestamp(timestamp)
        cost = _positive("cost", cost)
        if cost > self.limit:
            raise ValueError("cost must not exceed limit")
        if self._last is not None and now < self._last:
            raise ValueError("timestamps must be non-decreasing")
        self._last = now

        self._advance(now)
        window_start = self._window_index * self.window_s
        elapsed = now - window_start
        estimate = self._estimate(elapsed)

        if estimate + cost <= self.limit + _EPSILON:
            self._current += cost
            remaining = max(0.0, self.limit - (estimate + cost))
            return Decision(now, True, 0.0, remaining)
        remaining = max(0.0, self.limit - estimate)
        return Decision(now, False, self._retry_after(elapsed, cost), remaining)

    def _advance(self, now: float) -> None:
        index = math.floor(now / self.window_s)
        if self._window_index is None:
            self._window_index = index
        elif index == self._window_index + 1:
            self._previous, self._current = self._current, 0.0
            self._window_index = index
        elif index > self._window_index + 1:
            self._previous, self._current = 0.0, 0.0
            self._window_index = index

    def _estimate(self, elapsed: float) -> float:
        weight = max(0.0, 1.0 - elapsed / self.window_s)
        return self._previous * weight + self._current

    def _retry_after(self, elapsed: float, cost: float) -> float:
        """Seconds until ``cost`` would fit, assuming no further requests."""
        headroom = self.limit - self._current - cost
        if headroom >= -_EPSILON and self._previous > 0:
            # Fits later in this window once the previous window decays enough.
            needed = self.window_s * (1.0 - headroom / self._previous)
            return max(0.0, needed - elapsed)
        # Must wait for the next window, where the current count becomes the
        # previous one and decays from there.
        until_next = self.window_s - elapsed
        needed = self.window_s * (1.0 - (self.limit - cost) / self._current)
        return until_next + max(0.0, needed)


def simulate(limiter: Limiter, trace: Iterable[float], cost: float = 1.0) -> SimulationResult:
    """Replay ``trace`` (request timestamps) through ``limiter``.

    The whole trace is validated as finite and non-decreasing before any
    request is applied, so an invalid trace leaves the limiter untouched.
    """
    timestamps = [_timestamp(value) for value in trace]
    for earlier, later in zip(timestamps, timestamps[1:]):
        if later < earlier:
            raise ValueError("trace timestamps must be non-decreasing")
    _positive("cost", cost)

    decisions = tuple(limiter.attempt(t, cost) for t in timestamps)
    total = len(decisions)
    allowed = sum(1 for decision in decisions if decision.allowed)
    rejected = total - allowed
    return SimulationResult(
        decisions=decisions,
        total=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / total if total else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
