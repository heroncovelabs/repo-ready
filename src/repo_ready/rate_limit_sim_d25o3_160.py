"""Deterministic rate-limit simulators for API quotas.

Two classic limiters are modelled, both driven purely by caller-supplied
float timestamps in seconds (no wall-clock calls), so a simulation over the
same trace always yields the same decisions:

* :class:`TokenBucket` holds up to ``capacity`` tokens and refills
  continuously at ``refill_rate_per_s``.  A request is allowed when enough
  tokens are available, which lets short bursts up to ``capacity`` through.
* :class:`SlidingWindowCounter` keeps per-window counts aligned to multiples
  of ``window_s`` and estimates the rolling usage as the current count plus
  the previous count weighted by how much of the previous window still
  overlaps the sliding window.

:func:`simulate` replays a request trace through a limiter and returns the
per-request decisions together with aggregate rejection statistics.

Invalid parameters, non-finite or decreasing timestamps, and request costs
that could never be satisfied raise ``ValueError`` instead of silently
allowing traffic.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

# Tolerance absorbing float rounding when refilled tokens or decayed window
# weights land a hair below the exact boundary.
_EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request.

    ``retry_after_s`` is ``0.0`` for allowed requests, otherwise the minimum
    wait after ``timestamp`` before the same request would be allowed,
    assuming no other traffic.  ``remaining`` is the quota left after the
    decision (tokens for a bucket, request budget for a window counter).
    """

    timestamp: float
    cost: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationStats:
    """Aggregate statistics over a simulated trace."""

    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


@dataclass(frozen=True)
class SimulationResult:
    decisions: tuple[Decision, ...]
    stats: SimulationStats


class Limiter(Protocol):
    def request(self, timestamp: float, cost: float = 1.0) -> Decision: ...


def _positive(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return float(value)


def _timestamp(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    if not math.isfinite(value):
        raise ValueError("timestamp must be finite")
    return float(value)


class TokenBucket:
    """Token bucket that starts full and refills continuously."""

    def __init__(self, capacity: float, refill_rate_per_s: float) -> None:
        self.capacity = _positive("capacity", capacity)
        self.refill_rate_per_s = _positive("refill_rate_per_s", refill_rate_per_s)
        self._tokens = self.capacity
        self._last: float | None = None

    @property
    def tokens(self) -> float:
        """Tokens available as of the last processed timestamp."""
        return self._tokens

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        now = _timestamp(timestamp)
        cost = _positive("cost", cost)
        if cost > self.capacity:
            raise ValueError("cost exceeds capacity and can never be allowed")
        if self._last is not None:
            if now < self._last:
                raise ValueError("timestamps must be non-decreasing")
            refilled = self._tokens + (now - self._last) * self.refill_rate_per_s
            self._tokens = min(self.capacity, refilled)
        self._last = now

        if self._tokens + _EPSILON >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(now, cost, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.refill_rate_per_s
        return Decision(now, cost, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter allowing ``limit`` units per ``window_s``."""

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        self._window_start: float | None = None
        self._current = 0.0
        self._previous = 0.0
        self._last: float | None = None

    def _advance(self, now: float) -> None:
        start = math.floor(now / self.window_s) * self.window_s
        if self._window_start is None:
            self._window_start = start
        elif start > self._window_start:
            if start - self._window_start <= self.window_s * (1 + _EPSILON):
                self._previous = self._current
            else:
                self._previous = 0.0
            self._current = 0.0
            self._window_start = start

    def _estimate(self, now: float) -> float:
        assert self._window_start is not None
        overlap = 1.0 - (now - self._window_start) / self.window_s
        return self._current + self._previous * max(0.0, overlap)

    def _retry_after(self, now: float, cost: float) -> float:
        assert self._window_start is not None
        budget = self.limit - self._current - cost
        if budget >= 0 and self._previous > 0:
            # Wait inside the current window for the previous weight to decay.
            elapsed = self.window_s * (1.0 - budget / self._previous)
            return max(0.0, self._window_start + elapsed - now)
        # The current count itself blocks: wait into the next window, where it
        # becomes the decaying previous count.
        next_start = self._window_start + self.window_s
        elapsed = self.window_s * max(0.0, 1.0 - (self.limit - cost) / self._current)
        return next_start + elapsed - now

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        now = _timestamp(timestamp)
        cost = _positive("cost", cost)
        if cost > self.limit:
            raise ValueError("cost exceeds limit and can never be allowed")
        if self._last is not None and now < self._last:
            raise ValueError("timestamps must be non-decreasing")
        self._last = now
        self._advance(now)

        estimate = self._estimate(now)
        if estimate + cost <= self.limit + _EPSILON:
            self._current += cost
            remaining = max(0.0, self.limit - estimate - cost)
            return Decision(now, cost, True, 0.0, remaining)
        remaining = max(0.0, self.limit - estimate)
        return Decision(now, cost, False, self._retry_after(now, cost), remaining)


TraceItem = float | tuple[float, float]


def simulate(limiter: Limiter, trace: Iterable[TraceItem]) -> SimulationResult:
    """Replay ``trace`` through ``limiter``.

    Each trace item is either a timestamp (cost ``1``) or a
    ``(timestamp, cost)`` pair.  Timestamps must be non-decreasing.
    """
    decisions: list[Decision] = []
    previous: float | None = None
    for item in trace:
        if isinstance(item, tuple):
            if len(item) != 2:
                raise ValueError("trace pairs must be (timestamp, cost)")
            timestamp, cost = item
        else:
            timestamp, cost = item, 1.0
        timestamp = _timestamp(timestamp)
        if previous is not None and timestamp < previous:
            raise ValueError("trace timestamps must be non-decreasing")
        previous = timestamp
        decisions.append(limiter.request(timestamp, cost))

    total = len(decisions)
    allowed = sum(1 for decision in decisions if decision.allowed)
    rejected = total - allowed
    stats = SimulationStats(
        total=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / total if total else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
    return SimulationResult(tuple(decisions), stats)
