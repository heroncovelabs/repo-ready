"""Deterministic rate-limit simulators for API quotas.

Both limiters are driven purely by caller-supplied float timestamps (seconds),
so a trace always produces the same decisions. Nothing here reads the clock.

* ``TokenBucket`` refills continuously at ``rate_per_s`` up to ``capacity``.
* ``SlidingWindowCounter`` approximates a sliding window by weighting the
  previous fixed window's count by how much of it still overlaps the window
  ending at the request time.

Invalid parameters and non-monotonic timestamps raise ``ValueError`` before
any limiter state is changed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Protocol

# Absorbs float rounding so a request retried exactly at ``retry_after_s``
# is admitted instead of missing by a few ULPs.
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
    def allow(self, timestamp: float, cost: float = 1.0) -> Decision: ...


def _require_positive(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return float(value)


def _require_timestamp(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"timestamp must be a number, got {value!r}")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"timestamp must be a non-negative finite number, got {value!r}")
    return float(value)


def _require_cost(cost: float, ceiling: float, ceiling_name: str) -> float:
    cost = _require_positive("cost", cost)
    if cost > ceiling:
        raise ValueError(f"cost {cost} exceeds {ceiling_name} {ceiling} and can never be allowed")
    return cost


class TokenBucket:
    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _require_positive("rate_per_s", rate_per_s)
        self.capacity = _require_positive("capacity", capacity)
        self.tokens = self.capacity
        self.last_timestamp: float | None = None

    def allow(self, timestamp: float, cost: float = 1.0) -> Decision:
        timestamp = _require_timestamp(timestamp)
        cost = _require_cost(cost, self.capacity, "capacity")
        if self.last_timestamp is not None:
            if timestamp < self.last_timestamp:
                raise ValueError(
                    f"timestamp {timestamp} is earlier than previous {self.last_timestamp}"
                )
            elapsed = timestamp - self.last_timestamp
            self.tokens = min(self.capacity, self.tokens + elapsed * self.rate_per_s)
        self.last_timestamp = timestamp

        if self.tokens + _EPSILON >= cost:
            self.tokens = max(0.0, self.tokens - cost)
            return Decision(timestamp, True, 0.0, self.tokens)
        retry_after_s = (cost - self.tokens) / self.rate_per_s
        return Decision(timestamp, False, retry_after_s, self.tokens)


class SlidingWindowCounter:
    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _require_positive("limit", limit)
        self.window_s = _require_positive("window_s", window_s)
        self.window_index: int | None = None
        self.previous_count = 0.0
        self.current_count = 0.0
        self.last_timestamp: float | None = None

    def _advance(self, timestamp: float) -> None:
        index = math.floor(timestamp / self.window_s)
        if self.window_index is None or index > self.window_index + 1:
            self.previous_count = 0.0
            self.current_count = 0.0
        elif index == self.window_index + 1:
            self.previous_count = self.current_count
            self.current_count = 0.0
        self.window_index = index

    def _retry_after(self, elapsed_in_window: float, cost: float) -> float:
        room = self.limit - self.current_count - cost
        if room >= 0:
            # Admissible later in this window once the previous window's weight decays.
            return self.window_s * (1 - room / self.previous_count) - elapsed_in_window
        # Wait for the next window, where the current count becomes the decaying one.
        decay = self.window_s * (1 - (self.limit - cost) / self.current_count)
        return (self.window_s - elapsed_in_window) + max(0.0, decay)

    def allow(self, timestamp: float, cost: float = 1.0) -> Decision:
        timestamp = _require_timestamp(timestamp)
        cost = _require_cost(cost, self.limit, "limit")
        if self.last_timestamp is not None and timestamp < self.last_timestamp:
            raise ValueError(
                f"timestamp {timestamp} is earlier than previous {self.last_timestamp}"
            )
        self.last_timestamp = timestamp
        self._advance(timestamp)

        elapsed_in_window = timestamp - self.window_index * self.window_s
        previous_weight = max(0.0, 1 - elapsed_in_window / self.window_s)
        estimated = self.previous_count * previous_weight + self.current_count

        if estimated + cost <= self.limit + _EPSILON:
            self.current_count += cost
            remaining = max(0.0, self.limit - estimated - cost)
            return Decision(timestamp, True, 0.0, remaining)
        remaining = max(0.0, self.limit - estimated)
        retry_after_s = max(0.0, self._retry_after(elapsed_in_window, cost))
        return Decision(timestamp, False, retry_after_s, remaining)


def simulate(limiter: Limiter, timestamps: Iterable[float], cost: float = 1.0) -> SimulationResult:
    """Run a request trace through ``limiter`` and aggregate the decisions.

    The whole trace is validated as non-decreasing before the limiter is
    touched, so a bad trace leaves the limiter state unchanged.
    """
    trace = [_require_timestamp(t) for t in timestamps]
    for earlier, later in zip(trace, trace[1:]):
        if later < earlier:
            raise ValueError(f"trace is not monotonic: {later} follows {earlier}")
    previous = getattr(limiter, "last_timestamp", None)
    if trace and previous is not None and trace[0] < previous:
        raise ValueError(f"trace starts at {trace[0]}, before limiter time {previous}")

    decisions = tuple(limiter.allow(t, cost) for t in trace)
    allowed = sum(1 for d in decisions if d.allowed)
    rejected = len(decisions) - allowed
    rate = rejected / len(decisions) if decisions else 0.0
    return SimulationResult(decisions, len(decisions), allowed, rejected, rate)
