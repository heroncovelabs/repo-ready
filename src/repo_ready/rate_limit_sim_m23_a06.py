"""Deterministic rate-limit simulators for API quotas.

Two classic limiters are modelled, both driven purely by explicit float
timestamps (seconds) supplied by the caller; no wall clock is ever read, so
identical traces always yield identical decisions:

- :class:`TokenBucket`: a bucket of ``capacity`` tokens refilled continuously
  at ``refill_rate_per_s``. Bursts up to ``capacity`` are absorbed at once.
- :class:`SlidingWindowCounter`: fixed windows of ``window_s`` seconds whose
  counts are blended, weighting the previous window by how much of it still
  overlaps the sliding window ending at the request time.

Every decision reports whether the request was allowed, how long the caller
should wait before the same request would be allowed (``retry_after_s``,
``0.0`` when allowed) and the quota remaining afterwards. :func:`simulate`
replays a whole trace and aggregates rejection statistics.

Invalid parameters and non-monotonic or non-finite timestamps fail closed with
:class:`ValueError`; a rejected input never mutates limiter state. Only the
Python standard library is used.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

__all__ = [
    "Decision",
    "SimulationResult",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate",
]

# Tolerance absorbing float rounding when comparing quota against cost, so a
# refill that is exact on paper (e.g. 10 s at 0.1 tokens/s) is not rejected.
_EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of one request presented to a limiter."""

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
    def allow(self, timestamp: float, cost: float = 1.0) -> Decision: ...


def _positive(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return float(value)


def _timestamp(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"timestamp must be a number, got {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"timestamp must be finite, got {value!r}")
    return float(value)


def _check_monotonic(last: float | None, timestamp: float) -> None:
    if last is not None and timestamp < last:
        raise ValueError(
            f"timestamps must be non-decreasing: {timestamp!r} after {last!r}"
        )


def _check_cost(cost: float, ceiling: float, ceiling_name: str) -> float:
    cost = _positive("cost", cost)
    if cost > ceiling:
        raise ValueError(f"cost {cost!r} exceeds {ceiling_name} {ceiling!r}")
    return cost


class TokenBucket:
    """Token bucket starting full, refilled continuously over time."""

    def __init__(self, capacity: float, refill_rate_per_s: float) -> None:
        self.capacity = _positive("capacity", capacity)
        self.refill_rate_per_s = _positive("refill_rate_per_s", refill_rate_per_s)
        self._tokens = self.capacity
        self._last: float | None = None

    @property
    def tokens(self) -> float:
        """Tokens available as of the last processed timestamp."""
        return self._tokens

    def allow(self, timestamp: float, cost: float = 1.0) -> Decision:
        timestamp = _timestamp(timestamp)
        _check_monotonic(self._last, timestamp)
        cost = _check_cost(cost, self.capacity, "capacity")

        if self._last is not None:
            refill = (timestamp - self._last) * self.refill_rate_per_s
            self._tokens = min(self.capacity, self._tokens + refill)
        self._last = timestamp

        if self._tokens + _EPSILON >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(timestamp, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.refill_rate_per_s
        return Decision(timestamp, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter approximating a rolling ``limit`` per window.

    Windows are aligned to multiples of ``window_s``. The estimated usage at
    time ``t`` is ``previous * (1 - elapsed / window_s) + current`` where
    ``elapsed`` is the time since the current window started.
    """

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        self._window_index: int | None = None
        self._previous = 0.0
        self._current = 0.0
        self._last: float | None = None

    def _advance(self, timestamp: float) -> None:
        index = math.floor(timestamp / self.window_s)
        if self._window_index is not None and index != self._window_index:
            gap = index - self._window_index
            self._previous = self._current if gap == 1 else 0.0
            self._current = 0.0
        self._window_index = index

    def _retry_after(self, elapsed: float, cost: float) -> float:
        """Seconds until ``cost`` fits, assuming no further admitted requests."""
        headroom = self.limit - self._current - cost
        if headroom >= 0:
            # The previous window's weight decays enough within this window.
            target = self.window_s * (1 - headroom / self._previous)
            return max(0.0, target - elapsed)
        # Wait for the next window, where the current count becomes previous.
        target = self.window_s * (1 - (self.limit - cost) / self._current)
        return (self.window_s - elapsed) + max(0.0, target)

    def allow(self, timestamp: float, cost: float = 1.0) -> Decision:
        timestamp = _timestamp(timestamp)
        _check_monotonic(self._last, timestamp)
        cost = _check_cost(cost, self.limit, "limit")

        self._advance(timestamp)
        self._last = timestamp
        elapsed = timestamp - self._window_index * self.window_s
        weight = 1 - elapsed / self.window_s
        estimate = self._previous * weight + self._current

        if estimate + cost <= self.limit + _EPSILON:
            self._current += cost
            remaining = max(0.0, self.limit - estimate - cost)
            return Decision(timestamp, True, 0.0, remaining)
        remaining = max(0.0, self.limit - estimate)
        return Decision(timestamp, False, self._retry_after(elapsed, cost), remaining)


def simulate(limiter: Limiter, timestamps: Iterable[float]) -> SimulationResult:
    """Replay a trace of unit-cost requests and aggregate the decisions.

    The whole trace is validated before any request reaches the limiter, so
    an invalid trace raises :class:`ValueError` without partial results.
    """
    trace = [_timestamp(value) for value in timestamps]
    for previous, current in zip(trace, trace[1:]):
        _check_monotonic(previous, current)

    decisions = tuple(limiter.allow(timestamp) for timestamp in trace)
    allowed = sum(1 for decision in decisions if decision.allowed)
    total = len(decisions)
    rejected = total - allowed
    return SimulationResult(
        decisions=decisions,
        total=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / total if total else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
