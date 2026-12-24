"""Deterministic rate-limit simulators for API quotas.

Both limiters are driven purely by caller-supplied float timestamps (seconds);
nothing here reads the wall clock, so a given trace always yields the same
decisions.

* ``TokenBucket`` refills ``rate_per_s`` tokens per second up to ``capacity``
  and starts full, so it absorbs bursts of up to ``capacity`` requests.
* ``SlidingWindowCounter`` approximates a rolling window by weighting the
  previous fixed window's count by how much of it still overlaps the rolling
  window ending at the request time.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Protocol, Tuple


@dataclass(frozen=True)
class Decision:
    """Outcome of one request: whether it passed and the limiter state after it."""

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions for a trace plus aggregate rejection stats."""

    decisions: Tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float


class Limiter(Protocol):
    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision: ...


def _finite_number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return float(value)


def _positive_number(name: str, value: object) -> float:
    number = _finite_number(name, value)
    if number <= 0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return number


class _MonotonicClock:
    """Tracks the last seen timestamp and rejects any that go backwards."""

    def __init__(self) -> None:
        self._last: float | None = None

    def advance(self, timestamp: object) -> float:
        now = _finite_number("timestamp", timestamp)
        if self._last is not None and now < self._last:
            raise ValueError(f"timestamp {now} precedes previous timestamp {self._last}")
        self._last = now
        return now


class TokenBucket:
    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _positive_number("rate_per_s", rate_per_s)
        self.capacity = _positive_number("capacity", capacity)
        self._tokens = self.capacity
        self._clock = _MonotonicClock()
        self._last_refill: float | None = None

    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        cost = self._validate_cost(cost)
        now = self._clock.advance(timestamp)
        if self._last_refill is not None:
            refill = (now - self._last_refill) * self.rate_per_s
            self._tokens = min(self.capacity, self._tokens + refill)
        self._last_refill = now

        if self._tokens >= cost:
            self._tokens -= cost
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(now, False, retry_after, self._tokens)

    def _validate_cost(self, cost: float) -> float:
        cost = _positive_number("cost", cost)
        if cost > self.capacity:
            raise ValueError(f"cost {cost} exceeds capacity {self.capacity}")
        return cost


class SlidingWindowCounter:
    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _positive_number("limit", limit)
        self.window_s = _positive_number("window_s", window_s)
        self._clock = _MonotonicClock()
        self._window_index: int | None = None
        self._current = 0.0
        self._previous = 0.0

    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        cost = self._validate_cost(cost)
        now = self._clock.advance(timestamp)
        self._roll_to(now)
        elapsed = (now - self._window_index * self.window_s) / self.window_s
        estimate = self._previous * (1.0 - elapsed) + self._current

        if estimate + cost <= self.limit:
            self._current += cost
            return Decision(now, True, 0.0, max(0.0, self.limit - estimate - cost))
        retry_after = self._retry_after(elapsed, cost)
        return Decision(now, False, retry_after, max(0.0, self.limit - estimate))

    def _validate_cost(self, cost: float) -> float:
        cost = _positive_number("cost", cost)
        if cost > self.limit:
            raise ValueError(f"cost {cost} exceeds limit {self.limit}")
        return cost

    def _roll_to(self, now: float) -> None:
        index = math.floor(now / self.window_s)
        if self._window_index is not None and index != self._window_index:
            carried = self._current if index == self._window_index + 1 else 0.0
            self._previous, self._current = carried, 0.0
        self._window_index = index

    def _retry_after(self, elapsed: float, cost: float) -> float:
        """Seconds until a request of ``cost`` would pass if no others arrive."""
        headroom = self.limit - self._current - cost
        if headroom >= 0:
            # The previous window's weight alone blocks us; wait for it to decay.
            needed = 1.0 - headroom / self._previous
            return (needed - elapsed) * self.window_s
        # The current window is full; wait for it to become the previous one
        # and decay enough to fit the request.
        needed = max(0.0, 1.0 - (self.limit - cost) / self._current)
        return (1.0 - elapsed + needed) * self.window_s


def simulate(limiter: Limiter, timestamps: Iterable[float], cost: float = 1.0) -> SimulationResult:
    """Run a request trace through ``limiter`` and summarise the outcome.

    The whole trace is validated before any request reaches the limiter, so an
    invalid or decreasing trace raises ``ValueError`` without partial effects.
    """
    trace = [_finite_number("timestamp", timestamp) for timestamp in timestamps]
    for earlier, later in zip(trace, trace[1:]):
        if later < earlier:
            raise ValueError(f"trace is not monotonic: {later} follows {earlier}")
    decisions = tuple(limiter.acquire(timestamp, cost) for timestamp in trace)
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
