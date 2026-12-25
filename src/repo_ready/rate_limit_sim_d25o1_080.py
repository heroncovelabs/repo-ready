"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven purely by caller-supplied float
timestamps (seconds) so that simulations are reproducible and never consult
the wall clock:

* :class:`TokenBucket` refills ``rate_per_s`` tokens per second up to
  ``capacity``; a request is allowed when enough tokens are available.
* :class:`SlidingWindowCounter` approximates a sliding window by weighting the
  previous fixed window's count by how much of it still overlaps the sliding
  window, plus the current window's count.

Each decision reports whether the request was allowed, how long to wait
before an identical request would be allowed (``retry_after_s``) and the
remaining quota.  :func:`simulate` replays a trace of timestamps and adds
aggregate rejection statistics.

Invalid parameters (non-positive, non-finite or non-numeric rates,
capacities, limits, windows and costs) and timestamps that go backwards are
rejected with ``ValueError`` before any limiter state changes.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

# Tolerance for float accumulation so that retrying exactly ``retry_after_s``
# later is allowed despite rounding in the refill arithmetic.
_EPS = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request."""

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationStats:
    """Aggregate counts for a simulated trace."""

    total: int
    allowed: int
    denied: int
    rejection_rate: float
    max_retry_after_s: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions plus aggregate statistics."""

    decisions: tuple[Decision, ...]
    stats: SimulationStats


class Limiter(Protocol):
    def allow(self, timestamp: float, cost: float = 1.0) -> Decision: ...


def _positive(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return number


def _timestamp(value: object, last: float | None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("timestamp must be finite")
    if last is not None and number < last:
        raise ValueError("timestamps must be non-decreasing")
    return number


def _cost(value: object, maximum: float, maximum_name: str) -> float:
    cost = _positive("cost", value)
    if cost > maximum:
        raise ValueError(f"cost must not exceed {maximum_name}")
    return cost


class TokenBucket:
    """Token bucket that starts full and refills continuously."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _positive("rate_per_s", rate_per_s)
        self.capacity = _positive("capacity", capacity)
        self._tokens = self.capacity
        self._last: float | None = None

    @property
    def tokens(self) -> float:
        """Tokens available as of the last processed timestamp."""
        return self._tokens

    def allow(self, timestamp: float, cost: float = 1.0) -> Decision:
        t = _timestamp(timestamp, self._last)
        cost = _cost(cost, self.capacity, "capacity")
        if self._last is not None:
            self._tokens = min(self.capacity, self._tokens + (t - self._last) * self.rate_per_s)
        self._last = t
        if self._tokens + _EPS >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(t, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(t, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter over fixed windows aligned to timestamp zero."""

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        self._window_index: int | None = None
        self._previous = 0.0
        self._current = 0.0
        self._last: float | None = None

    def allow(self, timestamp: float, cost: float = 1.0) -> Decision:
        t = _timestamp(timestamp, self._last)
        cost = _cost(cost, self.limit, "limit")
        self._last = t
        self._advance(t)
        estimate = self._estimate(t)
        if estimate + cost <= self.limit + _EPS:
            self._current += cost
            return Decision(t, True, 0.0, max(0.0, self.limit - estimate - cost))
        return Decision(t, False, self._retry_after(t, cost), max(0.0, self.limit - estimate))

    def _advance(self, t: float) -> None:
        index = math.floor(t / self.window_s)
        if self._window_index is not None and index != self._window_index:
            self._previous = self._current if index == self._window_index + 1 else 0.0
            self._current = 0.0
        self._window_index = index

    def _window_start(self) -> float:
        assert self._window_index is not None
        return self._window_index * self.window_s

    def _estimate(self, t: float) -> float:
        weight = 1.0 - (t - self._window_start()) / self.window_s
        return self._previous * weight + self._current

    def _retry_after(self, t: float, cost: float) -> float:
        start = self._window_start()
        headroom = self.limit - cost - self._current
        if headroom >= 0:
            # Fits in this window once enough of the previous window decays.
            wait_until = start + self.window_s * (1.0 - headroom / self._previous)
        else:
            # Must wait for the next window, where this window's count decays.
            headroom = self.limit - cost
            fraction = max(0.0, 1.0 - headroom / self._current)
            wait_until = start + self.window_s * (1.0 + fraction)
        return max(0.0, wait_until - t)


def simulate(limiter: Limiter, trace: Iterable[float], cost: float = 1.0) -> SimulationResult:
    """Replay ``trace`` timestamps through ``limiter`` and summarize the outcome.

    The whole trace is validated as non-decreasing before any request is
    applied, so an invalid trace leaves the limiter untouched.
    """
    timestamps: list[float] = []
    last: float | None = None
    for value in trace:
        last = _timestamp(value, last)
        timestamps.append(last)

    decisions = tuple(limiter.allow(t, cost) for t in timestamps)
    allowed = sum(1 for decision in decisions if decision.allowed)
    denied = len(decisions) - allowed
    stats = SimulationStats(
        total=len(decisions),
        allowed=allowed,
        denied=denied,
        rejection_rate=denied / len(decisions) if decisions else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
    return SimulationResult(decisions, stats)
