"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven purely by caller-supplied float
timestamps (seconds) so that simulations are reproducible:

* :class:`TokenBucket` -- continuous refill at ``rate_per_s`` up to
  ``capacity`` tokens; bursts up to ``capacity`` are absorbed immediately.
* :class:`SlidingWindowCounter` -- the classic two-bucket approximation of a
  sliding window: the previous fixed window's count is weighted by how much of
  it still overlaps the sliding window ending at the request time.

:func:`simulate` replays a trace of request timestamps against a limiter and
returns per-request decisions plus aggregate rejection statistics.

All invalid input (non-positive rates/capacities, non-finite or decreasing
timestamps) fails closed with :class:`ValueError`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Protocol, Sequence

# Absolute tolerance used when comparing token/count balances so that a retry
# issued exactly ``retry_after_s`` later is not denied by float rounding.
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
    """Per-request decisions and aggregate rejection statistics for a trace."""

    decisions: List[Decision]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


class Limiter(Protocol):
    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision: ...


def _require_positive(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return float(value)


def _require_timestamp(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"timestamp must be a number, got {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"timestamp must be finite, got {value!r}")
    return float(value)


def _require_cost(cost: float, ceiling: float, ceiling_name: str) -> float:
    cost = _require_positive("cost", cost)
    if cost > ceiling:
        raise ValueError(f"cost {cost} exceeds {ceiling_name} {ceiling}; it could never be allowed")
    return cost


class _MonotonicClock:
    """Tracks the last seen timestamp and rejects time going backwards."""

    def __init__(self) -> None:
        self.last: Optional[float] = None

    def advance(self, timestamp: float) -> float:
        timestamp = _require_timestamp(timestamp)
        if self.last is not None and timestamp < self.last:
            raise ValueError(f"timestamp {timestamp} precedes previous timestamp {self.last}")
        self.last = timestamp
        return timestamp


class TokenBucket:
    """Token bucket that starts full and refills continuously."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _require_positive("rate_per_s", rate_per_s)
        self.capacity = _require_positive("capacity", capacity)
        self.tokens = self.capacity
        self._clock = _MonotonicClock()

    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        cost = _require_cost(cost, self.capacity, "capacity")
        previous = self._clock.last
        timestamp = self._clock.advance(timestamp)
        if previous is not None:
            elapsed = timestamp - previous
            self.tokens = min(self.capacity, self.tokens + elapsed * self.rate_per_s)

        if self.tokens + _EPS >= cost:
            self.tokens = max(0.0, self.tokens - cost)
            return Decision(timestamp, True, 0.0, self.tokens)

        retry_after = (cost - self.tokens) / self.rate_per_s
        return Decision(timestamp, False, retry_after, self.tokens)


class SlidingWindowCounter:
    """Sliding-window counter allowing ``limit`` units per ``window_s`` seconds.

    Fixed windows are aligned to multiples of ``window_s`` from timestamp 0.
    """

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _require_positive("limit", limit)
        self.window_s = _require_positive("window_s", window_s)
        self._clock = _MonotonicClock()
        self._window_index: Optional[int] = None
        self._current = 0.0
        self._previous = 0.0

    def _roll(self, timestamp: float) -> float:
        """Move to the fixed window containing ``timestamp``; return its start."""
        index = math.floor(timestamp / self.window_s)
        if self._window_index is None or index > self._window_index + 1:
            self._previous = 0.0
            self._current = 0.0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0.0
        self._window_index = index
        return index * self.window_s

    def _estimate(self, timestamp: float, window_start: float) -> float:
        overlap = 1.0 - (timestamp - window_start) / self.window_s
        return self._previous * overlap + self._current

    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        cost = _require_cost(cost, self.limit, "limit")
        timestamp = self._clock.advance(timestamp)
        window_start = self._roll(timestamp)
        estimate = self._estimate(timestamp, window_start)

        if estimate + cost <= self.limit + _EPS:
            self._current += cost
            remaining = max(0.0, self.limit - estimate - cost)
            return Decision(timestamp, True, 0.0, remaining)

        if self._current + cost <= self.limit:
            # Wait for enough of the previous window to slide out of view.
            needed = 1.0 - (self.limit - self._current - cost) / self._previous
            allowed_at = window_start + needed * self.window_s
        else:
            # The current window must itself become the (decaying) previous one.
            needed = max(0.0, 1.0 - (self.limit - cost) / self._current)
            allowed_at = window_start + self.window_s * (1.0 + needed)
        remaining = max(0.0, self.limit - estimate)
        return Decision(timestamp, False, max(0.0, allowed_at - timestamp), remaining)


def simulate(limiter: Limiter, timestamps: Sequence[float], cost: float = 1.0) -> SimulationResult:
    """Replay ``timestamps`` against ``limiter`` and summarise the outcome.

    The whole trace is validated before any request is applied, so an invalid
    trace leaves the limiter untouched.
    """
    checked = [_require_timestamp(t) for t in timestamps]
    for earlier, later in zip(checked, checked[1:]):
        if later < earlier:
            raise ValueError(f"trace is not monotonic: {later} follows {earlier}")
    _require_positive("cost", cost)

    decisions = [limiter.acquire(t, cost) for t in checked]
    allowed = sum(1 for d in decisions if d.allowed)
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
