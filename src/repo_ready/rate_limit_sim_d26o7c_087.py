"""Deterministic rate-limit simulators for API quotas.

Two classic limiters are modelled, both driven purely by caller-supplied
float timestamps (seconds) so simulations are reproducible and never read the
wall clock:

* :class:`TokenBucket` starts full with ``capacity`` tokens and refills
  continuously at ``rate_per_s`` tokens per second, so bursts up to the
  capacity are absorbed and the sustained rate is bounded by the refill rate.
* :class:`SlidingWindowCounter` keeps request counts for the current and
  previous fixed windows (aligned to multiples of ``window_s``) and weights
  the previous count by how much of it still overlaps the sliding window.

Every decision reports whether the request was allowed, how long to wait
before an identical request would be allowed (``retry_after_s``, ``0.0`` when
allowed) and the remaining quota afterwards.  :func:`simulate` replays a
trace and aggregates rejection statistics.

Invalid parameters, non-finite or decreasing timestamps raise ``ValueError``
before any limiter state is changed.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

# Absolute tolerance absorbing float drift, e.g. ten 0.1 s refills of 1 token/s.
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
    """Per-request decisions plus aggregate statistics for a trace."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


def _positive(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return float(value)


def _timestamp(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    if not math.isfinite(value) or value < 0:
        raise ValueError("timestamp must be a non-negative finite number")
    return float(value)


class _Limiter:
    """Shared timestamp bookkeeping for the concrete limiters."""

    def __init__(self, max_cost: float) -> None:
        self._max_cost = max_cost
        self._last_t: float | None = None

    def _advance(self, timestamp: float) -> float:
        t = _timestamp(timestamp)
        if self._last_t is not None and t < self._last_t:
            raise ValueError("timestamps must be non-decreasing")
        return t

    def _check_cost(self, cost: float) -> float:
        cost = _positive("cost", cost)
        if cost > self._max_cost:
            raise ValueError("cost must not exceed the limiter capacity")
        return cost

    def try_acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        raise NotImplementedError


class TokenBucket(_Limiter):
    """Token bucket holding at most ``capacity`` tokens, refilled continuously."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _positive("rate_per_s", rate_per_s)
        self.capacity = _positive("capacity", capacity)
        super().__init__(self.capacity)
        self._tokens = self.capacity

    @property
    def tokens(self) -> float:
        """Tokens available as of the last processed timestamp."""
        return self._tokens

    def try_acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        t = self._advance(timestamp)
        cost = self._check_cost(cost)
        if self._last_t is not None:
            refill = (t - self._last_t) * self.rate_per_s
            self._tokens = min(self.capacity, self._tokens + refill)
        self._last_t = t

        if self._tokens + _EPS >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(t, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(t, False, retry_after, self._tokens)


class SlidingWindowCounter(_Limiter):
    """Sliding-window counter allowing ``limit`` units per ``window_s`` seconds."""

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        super().__init__(self.limit)
        self._window_index = 0
        self._current = 0.0
        self._previous = 0.0

    def _roll(self, t: float) -> None:
        index = math.floor(t / self.window_s)
        if index == self._window_index + 1:
            self._previous = self._current
            self._current = 0.0
        elif index > self._window_index + 1:
            self._previous = 0.0
            self._current = 0.0
        self._window_index = index

    def try_acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        t = self._advance(timestamp)
        cost = self._check_cost(cost)
        self._roll(t)
        self._last_t = t

        window_start = self._window_index * self.window_s
        elapsed = t - window_start
        weight = 1.0 - elapsed / self.window_s
        estimate = self._previous * weight + self._current

        if estimate + cost <= self.limit + _EPS:
            self._current += cost
            remaining = max(0.0, self.limit - (estimate + cost))
            return Decision(t, True, 0.0, remaining)
        remaining = max(0.0, self.limit - estimate)
        return Decision(t, False, self._retry_after(elapsed, cost), remaining)

    def _retry_after(self, elapsed: float, cost: float) -> float:
        w = self.window_s
        if self._current + cost > self.limit + _EPS:
            # Must wait for the next window, where the current count becomes
            # the decaying previous count: current * (1 - x / w) + cost <= limit.
            x = w * (1.0 - (self.limit - cost) / self._current)
            return (w - elapsed) + max(0.0, x)
        # The previous window's weight alone blocks the request:
        # previous * (1 - x / w) + current + cost <= limit.
        x = w * (1.0 - (self.limit - self._current - cost) / self._previous)
        return max(0.0, x - elapsed)


def simulate(limiter: _Limiter, timestamps: Iterable[float], cost: float = 1.0) -> SimulationResult:
    """Replay ``timestamps`` through ``limiter`` and aggregate the decisions.

    The whole trace is validated (finite, non-negative, non-decreasing and not
    earlier than the limiter's last processed request) before any request is
    applied, so an invalid trace leaves the limiter untouched.
    """
    trace = [_timestamp(t) for t in timestamps]
    previous = limiter._last_t
    for t in trace:
        if previous is not None and t < previous:
            raise ValueError("timestamps must be non-decreasing")
        previous = t
    limiter._check_cost(cost)

    decisions = tuple(limiter.try_acquire(t, cost) for t in trace)
    total = len(decisions)
    allowed = sum(1 for d in decisions if d.allowed)
    rejected = total - allowed
    return SimulationResult(
        decisions=decisions,
        total=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / total if total else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
