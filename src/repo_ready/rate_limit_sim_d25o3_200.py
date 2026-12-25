"""Deterministic rate-limit simulators for API quotas.

Two classic limiters are provided, both driven purely by explicit float
timestamps (seconds) supplied by the caller; nothing here reads the wall
clock, so the same trace always yields the same decisions.

* :class:`TokenBucket` holds up to ``capacity`` tokens and refills
  continuously at ``rate_per_s``.  A request is allowed when enough tokens are
  available, which lets the bucket absorb bursts up to its capacity.
* :class:`SlidingWindowCounter` approximates a sliding window of length
  ``window_s`` by weighting the previous fixed window's count by how much of
  it still overlaps the sliding window, and allows at most ``limit`` requests
  in that estimate.

:func:`simulate` replays a trace of timestamps through a limiter and returns
per-request :class:`Decision` objects plus aggregate rejection statistics.
Invalid parameters and non-monotonic timestamps raise ``ValueError`` before
any limiter state is changed.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

# Absorbs float rounding so that retrying exactly ``retry_after_s`` later is
# always allowed.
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


def _check_monotonic(timestamp: float, last: float | None) -> None:
    if last is not None and timestamp < last:
        raise ValueError("timestamps must be non-decreasing")


class TokenBucket:
    """Token bucket that starts full and refills at ``rate_per_s``."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _positive("rate_per_s", rate_per_s)
        self.capacity = _positive("capacity", capacity)
        self._tokens = self.capacity
        self._last: float | None = None

    @property
    def last_timestamp(self) -> float | None:
        return self._last

    def allow(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Decide whether a request of ``cost`` tokens at ``timestamp`` passes."""
        now = _timestamp(timestamp)
        cost = _positive("cost", cost)
        if cost > self.capacity:
            raise ValueError("cost must not exceed capacity")
        _check_monotonic(now, self._last)

        if self._last is not None:
            elapsed = now - self._last
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate_per_s)
        self._last = now

        if self._tokens + _EPSILON >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter allowing ``limit`` requests per ``window_s``.

    Fixed windows are aligned to multiples of ``window_s`` from time zero.
    """

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        self._window_index: int | None = None
        self._current = 0.0
        self._previous = 0.0
        self._last: float | None = None

    @property
    def last_timestamp(self) -> float | None:
        return self._last

    def allow(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Decide whether a request of ``cost`` units at ``timestamp`` passes."""
        now = _timestamp(timestamp)
        cost = _positive("cost", cost)
        if cost > self.limit:
            raise ValueError("cost must not exceed limit")
        _check_monotonic(now, self._last)
        self._last = now

        index = math.floor(now / self.window_s)
        if self._window_index is None or index > self._window_index + 1:
            self._previous = 0.0
            self._current = 0.0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0.0
        self._window_index = index

        elapsed = now - index * self.window_s
        estimate = self._previous * (1.0 - elapsed / self.window_s) + self._current
        if estimate + cost <= self.limit + _EPSILON:
            self._current += cost
            remaining = max(0.0, self.limit - estimate - cost)
            return Decision(now, True, 0.0, remaining)
        remaining = max(0.0, self.limit - estimate)
        return Decision(now, False, self._retry_after(elapsed, cost), remaining)

    def _retry_after(self, elapsed: float, cost: float) -> float:
        """Smallest delay after which a request of ``cost`` would be allowed."""
        window = self.window_s
        # Fits in the current window once the previous window's weight decays;
        # a denial with headroom implies a non-zero previous count.
        headroom = self.limit - self._current - cost
        if headroom >= 0:
            return max(0.0, window * (1.0 - headroom / self._previous) - elapsed)
        # Next window: the current count becomes the decaying previous count.
        to_boundary = window - elapsed
        if self._current + cost <= self.limit:
            return to_boundary
        return to_boundary + window * (1.0 - (self.limit - cost) / self._current)


Limiter = TokenBucket | SlidingWindowCounter


def simulate(limiter: Limiter, trace: Iterable[float]) -> SimulationResult:
    """Replay ``trace`` timestamps (one unit-cost request each) through ``limiter``.

    The whole trace is validated before the limiter is touched, so an invalid
    trace raises ``ValueError`` without consuming any quota.
    """
    timestamps = [_timestamp(value) for value in trace]
    last = limiter.last_timestamp
    for timestamp in timestamps:
        _check_monotonic(timestamp, last)
        last = timestamp

    decisions = tuple(limiter.allow(timestamp) for timestamp in timestamps)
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
