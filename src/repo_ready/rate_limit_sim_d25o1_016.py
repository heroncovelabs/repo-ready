"""Deterministic rate-limit simulators for API quotas.

Both limiters are driven purely by caller-supplied float timestamps (seconds);
nothing here reads the wall clock, so replaying a trace always yields the same
decisions. Invalid parameters and non-monotonic traces fail closed with
``ValueError`` before any state is mutated.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Protocol

# Absorbs float drift such as 0.1 * 3 == 0.30000000000000004 when comparing
# token balances, so an exactly refilled token is never denied.
_EPSILON = 1e-9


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


class Limiter(Protocol):
    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision: ...


def _require_positive(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite positive number, got {value!r}")
    return float(value)


def _require_timestamp(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"timestamp must be a number, got {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"timestamp must be finite, got {value!r}")
    return float(value)


class _MonotonicClock:
    """Tracks the last observed timestamp and rejects time going backwards."""

    def __init__(self) -> None:
        self.last: float | None = None

    def check(self, timestamp: float) -> float:
        ts = _require_timestamp(timestamp)
        if self.last is not None and ts < self.last:
            raise ValueError(f"timestamp {ts} precedes previous timestamp {self.last}")
        return ts


class TokenBucket:
    """Bucket holding up to ``capacity`` tokens, refilled at ``rate_per_s``."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _require_positive("rate_per_s", rate_per_s)
        self.capacity = _require_positive("capacity", capacity)
        self.tokens = self.capacity
        self._clock = _MonotonicClock()

    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        cost = _require_positive("cost", cost)
        if cost > self.capacity:
            raise ValueError(f"cost {cost} exceeds bucket capacity {self.capacity}")
        ts = self._clock.check(timestamp)

        if self._clock.last is not None:
            elapsed = ts - self._clock.last
            self.tokens = min(self.capacity, self.tokens + elapsed * self.rate_per_s)
        self._clock.last = ts

        if self.tokens + _EPSILON >= cost:
            self.tokens = max(0.0, self.tokens - cost)
            return Decision(ts, True, 0.0, self.tokens)
        retry_after = (cost - self.tokens) / self.rate_per_s
        return Decision(ts, False, retry_after, self.tokens)


class SlidingWindowCounter:
    """Approximate sliding window: the previous fixed window's count is weighted
    by how much of it still overlaps the trailing ``window_s`` interval."""

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _require_positive("limit", limit)
        self.window_s = _require_positive("window_s", window_s)
        self.window_index: int | None = None
        self.window_start = 0.0
        self.current_count = 0.0
        self.previous_count = 0.0
        self._clock = _MonotonicClock()

    def _advance(self, ts: float) -> None:
        index = math.floor(ts / self.window_s)
        if index == self.window_index:
            return
        if self.window_index is not None and index == self.window_index + 1:
            self.previous_count = self.current_count
        else:
            self.previous_count = 0.0
        self.current_count = 0.0
        self.window_index = index
        self.window_start = index * self.window_s

    def _weighted(self, ts: float) -> float:
        overlap = 1.0 - (ts - self.window_start) / self.window_s
        return self.previous_count * overlap + self.current_count

    def _retry_after(self, ts: float, cost: float) -> float:
        headroom = self.limit - cost
        if self.current_count <= headroom:
            # Wait for enough of the previous window to slide out.
            fraction = 1.0 - (headroom - self.current_count) / self.previous_count
            ready_at = self.window_start + fraction * self.window_s
        else:
            # Current window is already over quota: wait into the next window
            # until the current count's weight decays below the headroom.
            fraction = max(0.0, 1.0 - headroom / self.current_count)
            ready_at = self.window_start + self.window_s + fraction * self.window_s
        return max(0.0, ready_at - ts)

    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        cost = _require_positive("cost", cost)
        if cost > self.limit:
            raise ValueError(f"cost {cost} exceeds window limit {self.limit}")
        ts = self._clock.check(timestamp)
        self._advance(ts)
        self._clock.last = ts

        weighted = self._weighted(ts)
        if weighted + cost <= self.limit + _EPSILON:
            self.current_count += cost
            return Decision(ts, True, 0.0, max(0.0, self.limit - weighted - cost))
        return Decision(ts, False, self._retry_after(ts, cost), max(0.0, self.limit - weighted))


def _validate_trace(timestamps: Iterable[float]) -> list[float]:
    trace: list[float] = []
    for value in timestamps:
        ts = _require_timestamp(value)
        if trace and ts < trace[-1]:
            raise ValueError(f"trace is not monotonic: {ts} follows {trace[-1]}")
        trace.append(ts)
    return trace


def simulate(limiter: Limiter, timestamps: Sequence[float], cost: float = 1.0) -> SimulationResult:
    """Replay a request trace through ``limiter`` and aggregate the decisions.

    The whole trace is validated up front so a non-monotonic or non-finite
    trace is rejected before any request reaches the limiter.
    """
    _require_positive("cost", cost)
    trace = _validate_trace(timestamps)
    decisions = tuple(limiter.acquire(ts, cost) for ts in trace)
    allowed = sum(1 for decision in decisions if decision.allowed)
    total = len(decisions)
    rejected = total - allowed
    return SimulationResult(
        decisions=decisions,
        total=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / total if total else 0.0,
    )
