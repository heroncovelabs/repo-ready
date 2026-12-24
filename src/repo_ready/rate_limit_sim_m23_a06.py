"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven purely by caller-supplied float
timestamps (seconds) so that simulations are reproducible and never consult
the wall clock:

- ``TokenBucket``: holds up to ``capacity`` tokens and refills continuously at
  ``rate_per_s``; a request is allowed when enough tokens are available.
- ``SlidingWindowCounter``: approximates a rolling window of ``window_s``
  seconds by weighting the previous fixed window's count by how much of it
  still overlaps the rolling window, and allows up to ``limit`` units.

``simulate`` replays a trace of request timestamps through a limiter and
returns per-request decisions plus aggregate rejection statistics.

Invalid parameters (non-positive or non-finite rates, capacities, limits,
windows or costs) and non-monotonic timestamps raise ``ValueError`` instead of
silently allowing traffic.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

# Tolerance for float rounding, so a request retried exactly ``retry_after_s``
# later is allowed even if the refill arithmetic lands a hair short.
EPSILON = 1e-9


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
    total_requests: int
    allowed_count: int
    rejected_count: int
    rejection_rate: float


class Limiter(Protocol):
    def request(self, timestamp: float, cost: float = 1.0) -> Decision: ...


def _require_positive(name: str, value: float) -> float:
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return value


def _require_timestamp(timestamp: float, last: float | None) -> float:
    timestamp = float(timestamp)
    if not math.isfinite(timestamp):
        raise ValueError(f"timestamp must be finite, got {timestamp!r}")
    if last is not None and timestamp < last:
        raise ValueError(f"timestamps must be non-decreasing: {timestamp!r} < {last!r}")
    return timestamp


def _require_cost(cost: float, maximum: float) -> float:
    cost = _require_positive("cost", cost)
    if cost > maximum:
        raise ValueError(f"cost {cost!r} exceeds the limiter maximum {maximum!r}")
    return cost


class TokenBucket:
    """Token bucket that starts full and refills at ``rate_per_s``."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _require_positive("rate_per_s", rate_per_s)
        self.capacity = _require_positive("capacity", capacity)
        self._tokens = self.capacity
        self._last: float | None = None

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        timestamp = _require_timestamp(timestamp, self._last)
        cost = _require_cost(cost, self.capacity)
        if self._last is not None:
            refill = (timestamp - self._last) * self.rate_per_s
            self._tokens = min(self.capacity, self._tokens + refill)
        self._last = timestamp

        if self._tokens + EPSILON >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(timestamp, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(timestamp, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter over fixed windows aligned to multiples of ``window_s``."""

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _require_positive("limit", limit)
        self.window_s = _require_positive("window_s", window_s)
        self._window_index: int | None = None
        self._previous = 0.0
        self._current = 0.0
        self._last: float | None = None

    def _advance(self, timestamp: float) -> None:
        index = math.floor(timestamp / self.window_s)
        if self._window_index is not None and index == self._window_index + 1:
            self._previous, self._current = self._current, 0.0
        elif self._window_index is None or index > self._window_index + 1:
            self._previous, self._current = 0.0, 0.0
        self._window_index = index

    def _estimate(self, fraction: float) -> float:
        return self._previous * (1.0 - fraction) + self._current

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        timestamp = _require_timestamp(timestamp, self._last)
        cost = _require_cost(cost, self.limit)
        self._last = timestamp
        self._advance(timestamp)

        window_start = self._window_index * self.window_s
        fraction = (timestamp - window_start) / self.window_s
        estimate = self._estimate(fraction)
        if estimate + cost <= self.limit + EPSILON:
            self._current += cost
            return Decision(timestamp, True, 0.0, max(0.0, self.limit - estimate - cost))

        headroom = self.limit - self._current - cost
        if headroom >= 0:
            # The previous window's weight decays enough within this window.
            target_fraction = 1.0 - headroom / self._previous
            retry_at = window_start + target_fraction * self.window_s
        else:
            # Wait for the next window, where this window's count becomes the decaying one.
            target_fraction = 1.0 - (self.limit - cost) / self._current
            retry_at = window_start + (1.0 + target_fraction) * self.window_s
        retry_after = max(0.0, retry_at - timestamp)
        return Decision(timestamp, False, retry_after, max(0.0, self.limit - estimate))


def simulate(limiter: Limiter, timestamps: Sequence[float], cost: float = 1.0) -> SimulationResult:
    """Replay a trace of request timestamps through ``limiter``.

    The whole trace is validated before any request is applied, so an invalid
    trace leaves the limiter untouched.
    """
    last: float | None = None
    for timestamp in timestamps:
        last = _require_timestamp(timestamp, last)

    decisions = tuple(limiter.request(timestamp, cost) for timestamp in timestamps)
    allowed = sum(1 for decision in decisions if decision.allowed)
    total = len(decisions)
    return SimulationResult(
        decisions=decisions,
        total_requests=total,
        allowed_count=allowed,
        rejected_count=total - allowed,
        rejection_rate=(total - allowed) / total if total else 0.0,
    )
