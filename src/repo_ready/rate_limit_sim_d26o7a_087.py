"""Deterministic rate-limit simulators for API quotas.

Two classic limiters are modelled, both driven purely by caller-supplied float
timestamps (seconds) so simulations are reproducible and never read a clock:

* :class:`TokenBucket` refills continuously at ``rate_per_s`` up to
  ``capacity`` tokens; each request spends ``cost`` tokens.
* :class:`SlidingWindowCounter` keeps per-window counts for fixed windows
  aligned to multiples of ``window_s`` and estimates the rolling count as the
  current window's count plus the previous window's count weighted by how much
  of it still overlaps the rolling window.

Denied requests consume nothing.  Every decision reports ``retry_after_s``: the
earliest delay after which the same request would be allowed, assuming no other
traffic.  :func:`simulate` replays a trace and aggregates rejection stats.

Invalid parameters and non-monotonic or non-finite timestamps fail closed with
``ValueError`` rather than being clamped or ignored.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

# Absorbs float rounding so a request retried exactly ``retry_after_s`` later
# is allowed.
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
    """Per-request decisions plus aggregate rejection stats for a trace."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


class Limiter(Protocol):
    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision: ...


def _positive(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return number


def _timestamp(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("timestamp must be finite")
    return number


class _MonotonicClock:
    """Tracks the last seen timestamp and rejects time going backwards."""

    def __init__(self) -> None:
        self._last: float | None = None

    def advance(self, value: object) -> float:
        timestamp = _timestamp(value)
        if self._last is not None and timestamp < self._last:
            raise ValueError("timestamps must be non-decreasing")
        self._last = timestamp
        return timestamp


class TokenBucket:
    """Token bucket refilling at ``rate_per_s`` up to ``capacity`` tokens.

    The bucket starts full unless ``initial_tokens`` is given.
    """

    def __init__(
        self, rate_per_s: float, capacity: float, initial_tokens: float | None = None
    ) -> None:
        self.rate_per_s = _positive("rate_per_s", rate_per_s)
        self.capacity = _positive("capacity", capacity)
        if initial_tokens is None:
            self._tokens = self.capacity
        else:
            if isinstance(initial_tokens, bool) or not isinstance(initial_tokens, (int, float)):
                raise ValueError("initial_tokens must be a number")
            if not 0 <= initial_tokens <= self.capacity:
                raise ValueError("initial_tokens must be between 0 and capacity")
            self._tokens = float(initial_tokens)
        self._clock = _MonotonicClock()
        self._refilled_at: float | None = None

    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        now = self._clock.advance(timestamp)
        cost = _positive("cost", cost)
        if cost > self.capacity:
            raise ValueError("cost exceeds capacity and can never be allowed")
        if self._refilled_at is not None:
            elapsed = now - self._refilled_at
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate_per_s)
        self._refilled_at = now

        if self._tokens + _EPSILON >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter allowing ``limit`` units per ``window_s`` seconds."""

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        self._clock = _MonotonicClock()
        self._window_index: int | None = None
        self._current = 0.0
        self._previous = 0.0

    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        now = self._clock.advance(timestamp)
        cost = _positive("cost", cost)
        if cost > self.limit:
            raise ValueError("cost exceeds limit and can never be allowed")
        self._roll(now)

        window_start = self._window_index * self.window_s
        fraction = (now - window_start) / self.window_s
        estimate = self._previous * (1.0 - fraction) + self._current
        if estimate + cost <= self.limit + _EPSILON:
            self._current += cost
            return Decision(now, True, 0.0, max(0.0, self.limit - estimate - cost))
        retry_at = self._earliest_allowed(window_start, cost)
        return Decision(now, False, max(0.0, retry_at - now), max(0.0, self.limit - estimate))

    def _roll(self, now: float) -> None:
        index = math.floor(now / self.window_s)
        if self._window_index is not None:
            if index == self._window_index + 1:
                self._previous, self._current = self._current, 0.0
            elif index > self._window_index + 1:
                self._previous, self._current = 0.0, 0.0
        self._window_index = index

    def _earliest_allowed(self, window_start: float, cost: float) -> float:
        """Earliest time ``cost`` fits, assuming no further traffic."""
        headroom = self.limit - self._current - cost
        if headroom >= 0:
            # Fits later in this window once the previous window's weight decays.
            needed = 1.0 - headroom / self._previous
            return window_start + needed * self.window_s
        # Must wait for the next window, where the current count becomes the
        # decaying previous count; ``self._current > 0`` since cost <= limit.
        needed = max(0.0, 1.0 - (self.limit - cost) / self._current)
        return window_start + (1.0 + needed) * self.window_s


def simulate(limiter: Limiter, timestamps: Iterable[float], cost: float = 1.0) -> SimulationResult:
    """Replay request ``timestamps`` through ``limiter`` and aggregate decisions.

    The whole trace is validated as finite and non-decreasing before any
    request is applied, so an invalid trace leaves the limiter untouched.
    """
    trace = [_timestamp(value) for value in timestamps]
    if any(later < earlier for earlier, later in zip(trace, trace[1:])):
        raise ValueError("timestamps must be non-decreasing")

    decisions = tuple(limiter.acquire(timestamp, cost) for timestamp in trace)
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
