"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven purely by caller-supplied float
timestamps (seconds) so that results are reproducible and never depend on the
wall clock:

- ``TokenBucket``: holds up to ``capacity`` tokens and refills continuously at
  ``rate_per_s``; a request is admitted when enough tokens are available.
- ``SlidingWindowCounter``: the classic two-window approximation, weighting
  the previous fixed window's count by how much of it still overlaps the
  sliding window ending at the request time.

Each ``acquire`` call returns a ``Decision`` with the allow/deny verdict, how
long to wait before the same request would be admitted (``retry_after_s``)
and the remaining quota. ``simulate`` replays a whole trace of timestamps and
aggregates rejection statistics.

All invalid inputs fail closed with ``ValueError``: non-positive or
non-finite rates, capacities, limits, windows and costs, costs that could
never be admitted, and timestamps that go backwards.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

# Tolerance absorbing float error in refill and window-weight arithmetic, so
# that e.g. 0.1 s at 10 tokens/s reliably yields one whole token.
EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
    decisions: tuple[Decision, ...]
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
        raise ValueError(f"{name} must be positive and finite, got {value!r}")
    return float(value)


def _require_timestamp(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"timestamp must be a number, got {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"timestamp must be finite, got {value!r}")
    return float(value)


class _MonotonicClock:
    """Tracks the last seen timestamp and rejects any that go backwards."""

    def __init__(self) -> None:
        self._last: float | None = None

    def advance(self, timestamp: float) -> float:
        ts = _require_timestamp(timestamp)
        if self._last is not None and ts < self._last:
            raise ValueError(
                f"timestamps must be non-decreasing: {ts!r} after {self._last!r}"
            )
        self._last = ts
        return ts


class TokenBucket:
    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _require_positive("rate_per_s", rate_per_s)
        self.capacity = _require_positive("capacity", capacity)
        self._tokens = self.capacity
        self._last_ts: float | None = None
        self._clock = _MonotonicClock()

    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        cost = _require_positive("cost", cost)
        if cost > self.capacity:
            raise ValueError(f"cost {cost!r} exceeds capacity {self.capacity!r}")
        ts = self._clock.advance(timestamp)
        if self._last_ts is not None:
            refill = (ts - self._last_ts) * self.rate_per_s
            self._tokens = min(self.capacity, self._tokens + refill)
        self._last_ts = ts

        if self._tokens + EPSILON >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(ts, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(ts, False, retry_after, self._tokens)


class SlidingWindowCounter:
    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _require_positive("limit", limit)
        self.window_s = _require_positive("window_s", window_s)
        self._window_index: int | None = None
        self._previous = 0.0
        self._current = 0.0
        self._clock = _MonotonicClock()

    def _roll(self, ts: float) -> None:
        index = math.floor(ts / self.window_s)
        if self._window_index is None or index > self._window_index + 1:
            self._previous = 0.0
            self._current = 0.0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0.0
        self._window_index = index

    def _retry_after(self, elapsed: float, cost: float) -> float:
        """Seconds until ``cost`` fits, assuming no further admissions."""
        headroom = self.limit - self._current - cost
        if headroom >= 0:
            # Fits later in this window once the previous window's weight decays.
            needed = self.window_s * (1.0 - headroom / self._previous)
            return max(0.0, needed - elapsed)
        # Wait for the next window, where the current count becomes "previous".
        until_next = self.window_s - elapsed
        needed = self.window_s * (1.0 - (self.limit - cost) / self._current)
        return until_next + max(0.0, needed)

    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        cost = _require_positive("cost", cost)
        if cost > self.limit:
            raise ValueError(f"cost {cost!r} exceeds limit {self.limit!r}")
        ts = self._clock.advance(timestamp)
        self._roll(ts)

        elapsed = ts - self._window_index * self.window_s
        weight = 1.0 - elapsed / self.window_s
        estimated = self._previous * weight + self._current

        if estimated + cost <= self.limit + EPSILON:
            self._current += cost
            remaining = max(0.0, self.limit - estimated - cost)
            return Decision(ts, True, 0.0, remaining)
        remaining = max(0.0, self.limit - estimated)
        return Decision(ts, False, self._retry_after(elapsed, cost), remaining)


def simulate(limiter: Limiter, trace: Sequence[float]) -> SimulationResult:
    """Replay request timestamps (one unit of cost each) through ``limiter``.

    The whole trace is validated before any request is applied, so an invalid
    trace leaves the limiter untouched.
    """
    timestamps = [_require_timestamp(ts) for ts in trace]
    for earlier, later in zip(timestamps, timestamps[1:]):
        if later < earlier:
            raise ValueError(
                f"trace timestamps must be non-decreasing: {later!r} after {earlier!r}"
            )

    decisions = tuple(limiter.acquire(ts) for ts in timestamps)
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
