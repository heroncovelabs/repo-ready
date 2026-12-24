"""Deterministic rate-limit simulators for API quotas.

Both limiters are driven purely by caller-supplied float timestamps (seconds);
no wall-clock is ever consulted, so a given trace always yields the same
decisions. Invalid parameters or non-monotonic timestamps raise ``ValueError``
before any limiter state is mutated (fail-closed).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

# Tolerance for float accumulation error when comparing token/request counts.
_EPS = 1e-9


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
    def check_timestamp(self, timestamp: float) -> None: ...

    def check_cost(self, cost: float) -> None: ...

    def allow(self, timestamp: float, cost: float = 1.0) -> Decision: ...


def _require_positive(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return float(value)


def _require_timestamp(value: float, last: float | None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"timestamp must be a number, got {value!r}")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"timestamp must be a non-negative finite number, got {value!r}")
    if last is not None and value < last:
        raise ValueError(f"timestamps must be non-decreasing: {value!r} < {last!r}")
    return float(value)


class TokenBucket:
    """Bucket of ``capacity`` tokens refilled continuously at ``rate_per_s``."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _require_positive("rate_per_s", rate_per_s)
        self.capacity = _require_positive("capacity", capacity)
        self.tokens = self.capacity
        self.last_timestamp: float | None = None

    def check_timestamp(self, timestamp: float) -> None:
        _require_timestamp(timestamp, self.last_timestamp)

    def check_cost(self, cost: float) -> None:
        if _require_positive("cost", cost) > self.capacity:
            raise ValueError(f"cost {cost!r} exceeds capacity {self.capacity!r}")

    def allow(self, timestamp: float, cost: float = 1.0) -> Decision:
        self.check_timestamp(timestamp)
        self.check_cost(cost)
        if self.last_timestamp is not None:
            elapsed = timestamp - self.last_timestamp
            self.tokens = min(self.capacity, self.tokens + elapsed * self.rate_per_s)
        self.last_timestamp = float(timestamp)

        if self.tokens + _EPS >= cost:
            self.tokens = max(0.0, self.tokens - cost)
            return Decision(float(timestamp), True, 0.0, self.tokens)
        retry_after = (cost - self.tokens) / self.rate_per_s
        return Decision(float(timestamp), False, retry_after, self.tokens)


class SlidingWindowCounter:
    """Approximate sliding window: previous fixed window weighted by overlap.

    Windows are aligned to multiples of ``window_s`` starting at timestamp 0.
    The estimated count at time ``t`` is
    ``previous * (1 - fraction_elapsed) + current``.
    """

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _require_positive("limit", limit)
        self.window_s = _require_positive("window_s", window_s)
        self.window_index: int | None = None
        self.current_count = 0.0
        self.previous_count = 0.0
        self.last_timestamp: float | None = None

    def check_timestamp(self, timestamp: float) -> None:
        _require_timestamp(timestamp, self.last_timestamp)

    def check_cost(self, cost: float) -> None:
        if _require_positive("cost", cost) > self.limit:
            raise ValueError(f"cost {cost!r} exceeds limit {self.limit!r}")

    def _advance(self, index: int) -> None:
        if self.window_index is None or index > self.window_index + 1:
            self.previous_count = 0.0
            self.current_count = 0.0
        elif index == self.window_index + 1:
            self.previous_count = self.current_count
            self.current_count = 0.0
        self.window_index = index

    def allow(self, timestamp: float, cost: float = 1.0) -> Decision:
        self.check_timestamp(timestamp)
        self.check_cost(cost)
        ts = float(timestamp)
        index = math.floor(ts / self.window_s)
        self._advance(index)
        self.last_timestamp = ts

        window_start = index * self.window_s
        fraction = (ts - window_start) / self.window_s
        estimate = self.previous_count * (1.0 - fraction) + self.current_count

        if estimate + cost <= self.limit + _EPS:
            self.current_count += cost
            remaining = max(0.0, self.limit - (estimate + cost))
            return Decision(ts, True, 0.0, remaining)

        headroom = self.limit - cost - self.current_count
        if headroom >= 0:
            # The previous window's weight decays enough within this window.
            target_fraction = 1.0 - headroom / self.previous_count
            retry_at = window_start + target_fraction * self.window_s
        else:
            # Wait for the next window, where the current count becomes the
            # decaying previous count and the new current count is zero.
            target_fraction = max(0.0, 1.0 - (self.limit - cost) / self.current_count)
            retry_at = window_start + (1.0 + target_fraction) * self.window_s
        remaining = max(0.0, self.limit - estimate)
        return Decision(ts, False, max(0.0, retry_at - ts), remaining)


def simulate(limiter: Limiter, timestamps: Sequence[float], cost: float = 1.0) -> SimulationResult:
    """Run a request trace through ``limiter`` and aggregate the decisions.

    The whole trace is validated before the limiter is touched, so an invalid
    trace leaves the limiter state unchanged.
    """
    limiter.check_cost(cost)
    previous: float | None = None
    for ts in timestamps:
        limiter.check_timestamp(ts)
        previous = _require_timestamp(ts, previous)

    decisions = tuple(limiter.allow(ts, cost) for ts in timestamps)
    allowed = sum(1 for d in decisions if d.allowed)
    total = len(decisions)
    rejected = total - allowed
    return SimulationResult(
        decisions=decisions,
        total=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / total if total else 0.0,
    )
