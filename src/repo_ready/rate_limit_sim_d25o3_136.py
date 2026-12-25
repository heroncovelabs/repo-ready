"""Deterministic rate-limit simulators for API quotas.

Two classic limiters are modelled, both driven purely by explicit float
timestamps (seconds) supplied by the caller, so results never depend on the
wall clock and are fully reproducible:

* :class:`TokenBucket` refills ``rate_per_s`` tokens per second up to
  ``capacity``; a request is allowed when enough tokens are available.
* :class:`SlidingWindowCounter` approximates a sliding window of length
  ``window_s`` by weighting the previous fixed window's count by how much of
  it still overlaps the sliding window.

:func:`simulate` replays a request trace through a limiter and returns the
per-request decisions plus aggregate rejection statistics.

Invalid parameters and non-monotonic timestamps fail closed with
``ValueError`` before any limiter state is mutated.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Union

# Tolerance absorbing float rounding when comparing token/request amounts.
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
    """Per-request decisions and aggregate statistics for a trace."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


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


class _Limiter:
    """Shared timestamp and cost bookkeeping for the limiters."""

    max_cost: float

    def __init__(self) -> None:
        self.last_timestamp: float | None = None

    def _advance(self, timestamp: object) -> float:
        t = _timestamp(timestamp)
        if self.last_timestamp is not None and t < self.last_timestamp:
            raise ValueError("timestamps must be non-decreasing")
        self.last_timestamp = t
        return t

    def check_cost(self, cost: object) -> float:
        """Validate ``cost``; requests larger than ``max_cost`` could never pass."""
        value = _positive("cost", cost)
        if value > self.max_cost:
            raise ValueError("cost must not exceed the limiter's capacity")
        return value


class TokenBucket(_Limiter):
    """Token bucket that starts full and refills continuously."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        super().__init__()
        self.rate_per_s = _positive("rate_per_s", rate_per_s)
        self.capacity = _positive("capacity", capacity)
        self.tokens = self.capacity
        self.max_cost = self.capacity

    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Try to take ``cost`` tokens at ``timestamp``."""
        cost = self.check_cost(cost)
        previous = self.last_timestamp
        t = self._advance(timestamp)
        if previous is not None:
            self.tokens = min(self.capacity, self.tokens + (t - previous) * self.rate_per_s)
        if self.tokens + _EPS >= cost:
            self.tokens = max(0.0, self.tokens - cost)
            return Decision(t, True, 0.0, self.tokens)
        retry_after = (cost - self.tokens) / self.rate_per_s
        return Decision(t, False, retry_after, self.tokens)


class SlidingWindowCounter(_Limiter):
    """Sliding-window counter allowing ``limit`` units per ``window_s``."""

    def __init__(self, limit: float, window_s: float) -> None:
        super().__init__()
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        self.max_cost = self.limit
        self._window_index: int | None = None
        self._previous_count = 0.0
        self._current_count = 0.0

    def _roll(self, t: float) -> float:
        """Move to the fixed window containing ``t``; return its start."""
        index = math.floor(t / self.window_s)
        if self._window_index is None or index > self._window_index + 1:
            self._previous_count = 0.0
            self._current_count = 0.0
        elif index == self._window_index + 1:
            self._previous_count = self._current_count
            self._current_count = 0.0
        self._window_index = index
        return index * self.window_s

    def _estimate(self, elapsed: float) -> float:
        weight = max(0.0, 1.0 - elapsed / self.window_s)
        return self._previous_count * weight + self._current_count

    def _retry_after(self, t: float, window_start: float, cost: float) -> float:
        """Earliest wait after which ``cost`` fits, assuming no other traffic."""
        headroom = self.limit - self._current_count - cost
        if headroom >= -_EPS:
            # Fits within this window once the previous window decays enough.
            offset = self.window_s * (1.0 - headroom / self._previous_count)
            return max(0.0, window_start + offset - t)
        # Must wait for the next window, where the current count decays.
        offset = self.window_s * (1.0 - (self.limit - cost) / self._current_count)
        return max(0.0, window_start + self.window_s + max(0.0, offset) - t)

    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Try to record ``cost`` units at ``timestamp``."""
        cost = self.check_cost(cost)
        t = self._advance(timestamp)
        window_start = self._roll(t)
        estimate = self._estimate(t - window_start)
        if estimate + cost <= self.limit + _EPS:
            self._current_count += cost
            return Decision(t, True, 0.0, max(0.0, self.limit - estimate - cost))
        retry_after = self._retry_after(t, window_start, cost)
        return Decision(t, False, retry_after, max(0.0, self.limit - estimate))


Limiter = Union[TokenBucket, SlidingWindowCounter]


def simulate(limiter: Limiter, timestamps: Iterable[float], cost: float = 1.0) -> SimulationResult:
    """Replay ``timestamps`` through ``limiter`` and summarise the decisions.

    The whole trace is validated before any request is applied, so an invalid
    trace leaves the limiter untouched.
    """
    trace = [_timestamp(t) for t in timestamps]
    previous = limiter.last_timestamp
    for t in trace:
        if previous is not None and t < previous:
            raise ValueError("timestamps must be non-decreasing")
        previous = t
    limiter.check_cost(cost)

    decisions = tuple(limiter.acquire(t, cost) for t in trace)
    allowed = sum(1 for d in decisions if d.allowed)
    rejected = len(decisions) - allowed
    return SimulationResult(
        decisions=decisions,
        total=len(decisions),
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / len(decisions) if decisions else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
