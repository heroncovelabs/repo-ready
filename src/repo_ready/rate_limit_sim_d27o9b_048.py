"""Deterministic token-bucket and sliding-window-counter rate-limit simulators.

Both limiters are driven purely by caller-supplied float timestamps (seconds);
nothing here reads the wall clock, so replaying the same trace always yields
the same decisions.

``TokenBucket`` starts full with ``capacity`` tokens and refills continuously
at ``rate_per_s`` tokens per second, so bursts up to ``capacity`` are absorbed.

``SlidingWindowCounter`` keeps request counts for fixed windows aligned to
multiples of ``window_s`` and approximates the sliding count as
``previous * (1 - elapsed_fraction) + current``.

``simulate`` replays a trace of request timestamps against a limiter and
returns per-request decisions plus aggregate rejection statistics.  Invalid
parameters, non-finite timestamps and non-monotonic traces raise
``ValueError`` before any limiter state is changed.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

# Absorbs float rounding so a request retried exactly ``retry_after_s`` later
# is admitted rather than denied by a last-bit error.
_EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``retry_after_s`` is ``0.0`` for allowed requests; for denied requests it
    is the shortest wait after which the same request would be admitted,
    assuming no other traffic.  ``remaining`` is the quota left after the
    decision.
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationReport:
    """Result of :func:`simulate`."""

    decisions: tuple[Decision, ...]
    total_requests: int
    allowed_count: int
    rejected_count: int
    rejection_rate: float
    max_retry_after_s: float


class RateLimiter(Protocol):
    def try_acquire(self, timestamp: float, cost: float = 1.0) -> Decision: ...


def _positive(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return float(value)


def _timestamp(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    if not math.isfinite(value):
        raise ValueError("timestamp must be finite")
    return float(value)


class TokenBucket:
    """Token bucket holding at most ``capacity`` tokens, refilled at ``rate_per_s``."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _positive(rate_per_s, "rate_per_s")
        self.capacity = _positive(capacity, "capacity")
        self._tokens = self.capacity
        self._last: float | None = None

    def try_acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        now = _timestamp(timestamp)
        cost = _positive(cost, "cost")
        if cost > self.capacity:
            raise ValueError("cost must not exceed capacity")
        if self._last is not None:
            if now < self._last:
                raise ValueError("timestamps must be non-decreasing")
            elapsed = now - self._last
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate_per_s)
        self._last = now

        if self._tokens + _EPSILON >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter allowing ``limit`` units per ``window_s`` seconds."""

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _positive(limit, "limit")
        self.window_s = _positive(window_s, "window_s")
        self._window_index: int | None = None
        self._previous = 0.0
        self._current = 0.0
        self._last: float | None = None

    def _advance(self, now: float) -> None:
        index = math.floor(now / self.window_s)
        if self._window_index is None or index > self._window_index + 1:
            self._previous = 0.0
            self._current = 0.0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0.0
        self._window_index = index

    def _elapsed_fraction(self, now: float) -> float:
        assert self._window_index is not None
        start = self._window_index * self.window_s
        return min(1.0, max(0.0, (now - start) / self.window_s))

    def _retry_after(self, now: float, cost: float) -> float:
        assert self._window_index is not None
        fraction = self._elapsed_fraction(now)
        if self._current + cost <= self.limit:
            # Fits later in this window once the previous window's weight decays.
            needed = 1.0 - (self.limit - self._current - cost) / self._previous
            return max(0.0, (needed - fraction) * self.window_s)
        # Must wait for the next window, where the current count becomes "previous".
        needed = max(0.0, 1.0 - (self.limit - cost) / self._current)
        next_start = (self._window_index + 1) * self.window_s
        return max(0.0, next_start + needed * self.window_s - now)

    def try_acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        now = _timestamp(timestamp)
        cost = _positive(cost, "cost")
        if cost > self.limit:
            raise ValueError("cost must not exceed limit")
        if self._last is not None and now < self._last:
            raise ValueError("timestamps must be non-decreasing")
        self._last = now
        self._advance(now)

        estimate = self._previous * (1.0 - self._elapsed_fraction(now)) + self._current
        if estimate + cost <= self.limit + _EPSILON:
            self._current += cost
            return Decision(now, True, 0.0, max(0.0, self.limit - estimate - cost))
        retry_after = self._retry_after(now, cost)
        return Decision(now, False, retry_after, max(0.0, self.limit - estimate))


def simulate(limiter: RateLimiter, timestamps: Sequence[float]) -> SimulationReport:
    """Replay ``timestamps`` (one unit-cost request each) against ``limiter``.

    The whole trace is validated before any request is applied, so an invalid
    trace leaves the limiter untouched.
    """
    trace = [_timestamp(value) for value in timestamps]
    if any(later < earlier for earlier, later in zip(trace, trace[1:])):
        raise ValueError("timestamps must be non-decreasing")

    decisions = tuple(limiter.try_acquire(now) for now in trace)
    allowed = sum(1 for decision in decisions if decision.allowed)
    rejected = len(decisions) - allowed
    return SimulationReport(
        decisions=decisions,
        total_requests=len(decisions),
        allowed_count=allowed,
        rejected_count=rejected,
        rejection_rate=rejected / len(decisions) if decisions else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
