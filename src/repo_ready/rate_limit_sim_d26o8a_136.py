"""Deterministic rate-limit simulators for API quotas.

Two classic limiters are provided, both driven purely by explicit float
timestamps (seconds) so results are reproducible and never depend on the wall
clock:

* :class:`TokenBucket` - a bucket of ``capacity`` tokens refilled continuously
  at ``rate_per_s``.  It starts full, so bursts up to ``capacity`` are absorbed.
* :class:`SlidingWindowCounter` - the fixed-window-pair approximation of a
  sliding window: the previous window's count is weighted by how much of it
  still overlaps the sliding window ending at the request time.

:func:`simulate` replays a request trace through a limiter and returns the
per-request decisions together with aggregate rejection statistics.

All validation fails closed: non-positive or non-finite rates, capacities,
limits, windows or costs, and timestamps that go backwards raise
``ValueError`` before any limiter state is changed.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

# Tolerance for float rounding when comparing available capacity to a cost, so
# a request retried exactly ``retry_after_s`` later is allowed.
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
    """Per-request decisions plus aggregate rejection statistics."""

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
    if not math.isfinite(value):
        raise ValueError("timestamp must be finite")
    return float(value)


class TokenBucket:
    """Token bucket refilled continuously at ``rate_per_s`` up to ``capacity``."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _positive("rate_per_s", rate_per_s)
        self.capacity = _positive("capacity", capacity)
        self._tokens = self.capacity
        self._last: float | None = None

    def validate(self, timestamp: float, cost: float = 1.0) -> None:
        """Raise ``ValueError`` unless a request could be applied as given."""
        if _positive("cost", cost) > self.capacity:
            raise ValueError("cost must not exceed capacity")
        timestamp = _timestamp(timestamp)
        if self._last is not None and timestamp < self._last:
            raise ValueError("timestamps must be non-decreasing")

    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Try to take ``cost`` tokens at ``timestamp``."""
        self.validate(timestamp, cost)
        timestamp, cost = float(timestamp), float(cost)
        if self._last is not None:
            elapsed = timestamp - self._last
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate_per_s)
        self._last = timestamp
        if self._tokens + _EPSILON >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(timestamp, True, 0.0, self._tokens)
        retry_after_s = (cost - self._tokens) / self.rate_per_s
        return Decision(timestamp, False, retry_after_s, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter allowing ``limit`` units per ``window_s`` seconds.

    Windows are aligned to multiples of ``window_s``.  The estimated usage at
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

    def validate(self, timestamp: float, cost: float = 1.0) -> None:
        """Raise ``ValueError`` unless a request could be applied as given."""
        if _positive("cost", cost) > self.limit:
            raise ValueError("cost must not exceed limit")
        timestamp = _timestamp(timestamp)
        if self._last is not None and timestamp < self._last:
            raise ValueError("timestamps must be non-decreasing")

    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Try to consume ``cost`` units of quota at ``timestamp``."""
        self.validate(timestamp, cost)
        timestamp, cost = float(timestamp), float(cost)
        self._last = timestamp
        self._advance(math.floor(timestamp / self.window_s))
        elapsed = timestamp - self._window_index * self.window_s
        weight = 1.0 - elapsed / self.window_s
        estimate = self._previous * weight + self._current
        if estimate + cost <= self.limit + _EPSILON:
            self._current += cost
            remaining = max(0.0, self.limit - estimate - cost)
            return Decision(timestamp, True, 0.0, remaining)
        remaining = max(0.0, self.limit - estimate)
        return Decision(timestamp, False, self._retry_after(elapsed, cost), remaining)

    def _advance(self, index: int) -> None:
        if self._window_index is None:
            self._window_index = index
        elif index == self._window_index + 1:
            self._previous, self._current = self._current, 0.0
            self._window_index = index
        elif index > self._window_index + 1:
            self._previous, self._current = 0.0, 0.0
            self._window_index = index

    def _retry_after(self, elapsed: float, cost: float) -> float:
        """Seconds until the estimate leaves room for ``cost`` (no other traffic)."""
        headroom = self.limit - self._current - cost
        if headroom >= 0 and self._previous > 0:
            # Wait for the previous window's weight to decay within this window.
            needed = self.window_s * (1.0 - headroom / self._previous)
            if needed < self.window_s:
                return max(0.0, needed - elapsed)
        # Otherwise wait for the next window, where the current count decays.
        until_next = self.window_s - elapsed
        if self._current + cost <= self.limit:
            return until_next
        needed = self.window_s * (1.0 - (self.limit - cost) / self._current)
        return until_next + needed


def simulate(
    limiter: TokenBucket | SlidingWindowCounter,
    timestamps: Iterable[float],
    cost: float = 1.0,
) -> SimulationResult:
    """Replay ``timestamps`` through ``limiter``, each request costing ``cost``.

    The whole trace is validated before any request is applied, so an invalid
    or non-monotonic trace raises ``ValueError`` and leaves the limiter intact.
    """
    _positive("cost", cost)
    trace = list(timestamps)
    previous: float | None = None
    for timestamp in trace:
        limiter.validate(timestamp, cost)
        if previous is not None and timestamp < previous:
            raise ValueError("timestamps must be non-decreasing")
        previous = timestamp
    decisions = tuple(limiter.acquire(timestamp, cost) for timestamp in trace)
    allowed = sum(1 for decision in decisions if decision.allowed)
    rejected = len(decisions) - allowed
    return SimulationResult(
        decisions=decisions,
        total=len(decisions),
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / len(decisions) if decisions else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
