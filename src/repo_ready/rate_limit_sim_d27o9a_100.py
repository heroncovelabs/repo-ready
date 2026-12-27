"""Deterministic rate-limit simulators for API quotas.

Two classic limiters are modelled, both driven purely by explicit float
timestamps (seconds) supplied by the caller, so results are reproducible and
never depend on the wall clock:

* :class:`TokenBucket` holds up to ``capacity`` tokens and refills
  continuously at ``refill_rate_per_s``.  It starts full, which lets it absorb
  bursts up to its capacity.
* :class:`SlidingWindowCounter` approximates a sliding window by weighting the
  previous fixed window's count by how much of it still overlaps the sliding
  window, plus the current fixed window's count.  Fixed windows are aligned to
  multiples of ``window_s``.

:func:`simulate` replays a request trace through a limiter and returns
per-request :class:`Decision` records plus aggregate rejection statistics.

Invalid parameters and non-monotonic timestamps raise ``ValueError`` before
any limiter state changes (fail-closed).
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

# Tolerance for float rounding so a request made exactly at ``retry_after_s``
# is admitted even if refill arithmetic lands a hair below the cost.
_EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``retry_after_s`` is ``0.0`` for allowed requests; for denied requests it
    is the minimum wait after which the same request would be allowed if no
    other requests arrive.  ``remaining`` is the capacity left after the
    decision (tokens for a bucket, request budget for a window counter).
    """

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
    def check(self, timestamp: float, cost: float = 1.0) -> Decision: ...


class TokenBucket:
    """Token bucket that starts full and refills continuously."""

    def __init__(self, capacity: float, refill_rate_per_s: float) -> None:
        self.capacity = _positive("capacity", capacity)
        self.refill_rate_per_s = _positive("refill_rate_per_s", refill_rate_per_s)
        self._tokens = self.capacity
        self._last: float | None = None

    @property
    def tokens(self) -> float:
        """Tokens available as of the last observed timestamp."""
        return self._tokens

    def check(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Decide whether a request of ``cost`` tokens at ``timestamp`` is allowed."""
        timestamp = _timestamp(timestamp, self._last)
        cost = _cost(cost, self.capacity, "capacity")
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
    """Sliding-window-counter limiter allowing ``limit`` requests per ``window_s``."""

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        self._window_start: float | None = None
        self._previous = 0.0
        self._current = 0.0
        self._last: float | None = None

    def check(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Decide whether a request of ``cost`` units at ``timestamp`` is allowed."""
        timestamp = _timestamp(timestamp, self._last)
        cost = _cost(cost, self.limit, "limit")
        self._advance(timestamp)
        self._last = timestamp

        elapsed = timestamp - self._window_start
        estimate = self._estimate(elapsed)
        if estimate + cost <= self.limit + _EPSILON:
            self._current += cost
            remaining = max(0.0, self.limit - self._estimate(elapsed))
            return Decision(timestamp, True, 0.0, remaining)
        retry_after = self._retry_after(elapsed, cost)
        return Decision(timestamp, False, retry_after, max(0.0, self.limit - estimate))

    def _advance(self, timestamp: float) -> None:
        start = math.floor(timestamp / self.window_s) * self.window_s
        if self._window_start is None:
            self._window_start = start
            return
        if start == self._window_start:
            return
        if start - self._window_start <= self.window_s * (1 + _EPSILON):
            self._previous = self._current
        else:
            self._previous = 0.0
        self._current = 0.0
        self._window_start = start

    def _estimate(self, elapsed: float) -> float:
        overlap = max(0.0, 1.0 - elapsed / self.window_s)
        return self._previous * overlap + self._current

    def _retry_after(self, elapsed: float, cost: float) -> float:
        # Budget left for the previous window's weighted share once ``cost``
        # and the current window's count are accounted for.
        budget = self.limit - self._current - cost
        if budget >= 0 and self._previous > 0:
            # The previous window's weight decays enough within this window.
            needed = self.window_s * (1.0 - budget / self._previous)
            return max(0.0, needed - elapsed)
        # Wait for the next window, where the current count becomes the
        # previous one and decays from full weight.
        until_next = self.window_s - elapsed
        next_budget = self.limit - cost
        if self._current <= next_budget:
            return until_next
        return until_next + self.window_s * (1.0 - next_budget / self._current)


def simulate(limiter: Limiter, trace: Iterable[float]) -> SimulationResult:
    """Replay request timestamps through ``limiter`` and summarize decisions.

    The whole trace is validated (finite, non-decreasing) before any request
    is applied, so an invalid trace leaves the limiter untouched.
    """
    timestamps = list(trace)
    previous: float | None = None
    for value in timestamps:
        previous = _timestamp(value, previous)

    decisions = tuple(limiter.check(timestamp) for timestamp in timestamps)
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


def _number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _positive(name: str, value: object) -> float:
    number = _number(name, value)
    if number <= 0:
        raise ValueError(f"{name} must be positive")
    return number


def _timestamp(value: object, previous: float | None) -> float:
    timestamp = _number("timestamp", value)
    if previous is not None and timestamp < previous:
        raise ValueError("timestamps must be non-decreasing")
    return timestamp


def _cost(value: object, maximum: float, maximum_name: str) -> float:
    cost = _positive("cost", value)
    if cost > maximum:
        raise ValueError(f"cost must not exceed {maximum_name}")
    return cost
