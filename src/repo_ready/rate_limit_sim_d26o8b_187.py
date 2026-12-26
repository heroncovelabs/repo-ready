"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven purely by explicit float timestamps
(seconds) so that simulations are reproducible and never read the wall clock:

- ``TokenBucket``: holds up to ``capacity`` tokens and refills continuously at
  ``rate_per_s``; bursts up to ``capacity`` are absorbed immediately.
- ``SlidingWindowCounter``: allows ``limit`` requests per ``window_s``, using
  the classic weighted estimate ``previous * (1 - elapsed / window) + current``
  over fixed windows aligned to multiples of ``window_s``.

Each ``try_acquire`` call returns a ``Decision`` with the allow/deny verdict,
the ``retry_after_s`` needed before the same request would be allowed, and the
remaining quota. ``simulate`` replays a request trace and aggregates the
rejection statistics. Invalid parameters and non-monotonic or non-finite
timestamps fail closed with ``ValueError`` before any state is mutated.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Protocol

# Tolerance absorbing float rounding so that waiting exactly retry_after_s
# (or an exact refill) is always enough to be allowed.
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


class Limiter(Protocol):
    def try_acquire(self, timestamp: float, cost: float = 1.0) -> Decision: ...


def _require_positive(name: str, value: float) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")


def _require_timestamp(timestamp: float, last: float | None) -> None:
    if isinstance(timestamp, bool) or not isinstance(timestamp, (int, float)):
        raise ValueError(f"timestamp must be a number, got {timestamp!r}")
    if not math.isfinite(timestamp):
        raise ValueError(f"timestamp must be finite, got {timestamp!r}")
    if last is not None and timestamp < last:
        raise ValueError(f"timestamp {timestamp!r} precedes previous timestamp {last!r}")


class TokenBucket:
    def __init__(self, rate_per_s: float, capacity: float) -> None:
        _require_positive("rate_per_s", rate_per_s)
        _require_positive("capacity", capacity)
        self.rate_per_s = float(rate_per_s)
        self.capacity = float(capacity)
        self.tokens = self.capacity
        self._last_ts: float | None = None

    def try_acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        _require_timestamp(timestamp, self._last_ts)
        _require_positive("cost", cost)
        if cost > self.capacity:
            raise ValueError(f"cost {cost!r} exceeds capacity {self.capacity!r}")

        if self._last_ts is not None:
            elapsed = timestamp - self._last_ts
            self.tokens = min(self.capacity, self.tokens + elapsed * self.rate_per_s)
        self._last_ts = float(timestamp)

        if self.tokens + EPSILON >= cost:
            self.tokens = max(0.0, self.tokens - cost)
            return Decision(timestamp, True, 0.0, self.tokens)
        retry_after_s = (cost - self.tokens) / self.rate_per_s
        return Decision(timestamp, False, retry_after_s, self.tokens)


class SlidingWindowCounter:
    def __init__(self, limit: float, window_s: float) -> None:
        _require_positive("limit", limit)
        _require_positive("window_s", window_s)
        self.limit = float(limit)
        self.window_s = float(window_s)
        self._window_index: int | None = None
        self._previous = 0.0
        self._current = 0.0
        self._last_ts: float | None = None

    def _roll(self, timestamp: float) -> None:
        index = math.floor(timestamp / self.window_s)
        if index == self._window_index:
            return
        if self._window_index is not None and index == self._window_index + 1:
            self._previous = self._current
        else:
            self._previous = 0.0
        self._current = 0.0
        self._window_index = index

    def _estimate(self, timestamp: float) -> float:
        window_start = self._window_index * self.window_s
        weight = 1.0 - (timestamp - window_start) / self.window_s
        return self._previous * weight + self._current

    def try_acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        _require_timestamp(timestamp, self._last_ts)
        _require_positive("cost", cost)
        if cost > self.limit:
            raise ValueError(f"cost {cost!r} exceeds limit {self.limit!r}")

        self._roll(timestamp)
        self._last_ts = float(timestamp)
        estimate = self._estimate(timestamp)

        if estimate + cost <= self.limit + EPSILON:
            self._current += cost
            remaining = max(0.0, self.limit - estimate - cost)
            return Decision(timestamp, True, 0.0, remaining)
        remaining = max(0.0, self.limit - estimate)
        return Decision(timestamp, False, self._retry_after(timestamp, cost), remaining)

    def _retry_after(self, timestamp: float, cost: float) -> float:
        window_start = self._window_index * self.window_s
        headroom = self.limit - self._current - cost
        if headroom >= 0:
            # The previous window's decaying weight is the blocker; wait until
            # it has decayed enough within the current window.
            allowed_at = window_start + self.window_s * (1.0 - headroom / self._previous)
        else:
            # The current window alone is over quota; in the next window it
            # becomes the decaying "previous" count.
            fraction = 1.0 - (self.limit - cost) / self._current
            allowed_at = window_start + self.window_s * (1.0 + fraction)
        return max(0.0, allowed_at - timestamp)


def simulate(limiter: Limiter, timestamps: Iterable[float], cost: float = 1.0) -> SimulationResult:
    """Replay a trace of request timestamps, each consuming ``cost`` units."""
    trace: Sequence[float] = tuple(timestamps)
    _require_positive("cost", cost)
    last: float | None = None
    for timestamp in trace:
        _require_timestamp(timestamp, last)
        last = timestamp

    decisions = tuple(limiter.try_acquire(timestamp, cost) for timestamp in trace)
    allowed = sum(1 for decision in decisions if decision.allowed)
    rejected = len(decisions) - allowed
    rejection_rate = rejected / len(decisions) if decisions else 0.0
    return SimulationResult(decisions, len(decisions), allowed, rejected, rejection_rate)
