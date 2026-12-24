"""Deterministic rate-limit simulators for API quotas.

Two classic limiters are modelled, both driven purely by caller-supplied float
timestamps (seconds) so that every run is reproducible and no wall clock is
ever consulted:

- ``TokenBucket``: holds up to ``capacity`` tokens and refills continuously at
  ``rate_per_s``. A request is allowed when enough tokens are available, which
  lets the bucket absorb bursts up to its capacity.
- ``SlidingWindowCounter``: counts requests in fixed windows of ``window_s``
  seconds and estimates the rolling count by weighting the previous window by
  the fraction of it still inside the sliding window.

``simulate`` replays a request trace through a limiter and returns one
``Decision`` per request (allow/deny, ``retry_after_s`` and remaining quota)
plus aggregate rejection statistics.

All parameters are validated fail-closed: non-positive or non-finite rates,
capacities, limits, windows and costs, as well as timestamps that go
backwards, raise ``ValueError`` before any limiter state is changed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Protocol

# Tolerance for float accumulation, e.g. ``3 * 0.1`` refilled tokens.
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
    """Per-request decisions and aggregate rejection statistics for a trace."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


class Limiter(Protocol):
    @property
    def last_timestamp(self) -> float | None: ...

    def request(self, timestamp: float, cost: float = 1.0) -> Decision: ...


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


def _require_monotonic(timestamp: float, last: float | None) -> None:
    if last is not None and timestamp < last:
        raise ValueError(f"timestamp {timestamp!r} precedes previous timestamp {last!r}")


class TokenBucket:
    """Token bucket that starts full and refills at ``rate_per_s``."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _require_positive("rate_per_s", rate_per_s)
        self.capacity = _require_positive("capacity", capacity)
        self._tokens = self.capacity
        self._last: float | None = None

    @property
    def last_timestamp(self) -> float | None:
        return self._last

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        timestamp = _require_timestamp(timestamp)
        cost = _require_positive("cost", cost)
        if cost > self.capacity:
            raise ValueError(f"cost {cost!r} exceeds capacity {self.capacity!r}")
        _require_monotonic(timestamp, self._last)

        if self._last is not None:
            refill = (timestamp - self._last) * self.rate_per_s
            self._tokens = min(self.capacity, self._tokens + refill)
        self._last = timestamp

        if self._tokens + _EPSILON >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(timestamp, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(timestamp, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter allowing ``limit`` units per ``window_s`` seconds.

    The rolling count is estimated as
    ``previous * (1 - elapsed / window_s) + current`` where ``elapsed`` is the
    time since the start of the current fixed window.
    """

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _require_positive("limit", limit)
        self.window_s = _require_positive("window_s", window_s)
        self._window_index: int | None = None
        self._previous = 0.0
        self._current = 0.0
        self._last: float | None = None

    @property
    def last_timestamp(self) -> float | None:
        return self._last

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        timestamp = _require_timestamp(timestamp)
        cost = _require_positive("cost", cost)
        if cost > self.limit:
            raise ValueError(f"cost {cost!r} exceeds limit {self.limit!r}")
        _require_monotonic(timestamp, self._last)
        self._last = timestamp

        self._advance(math.floor(timestamp / self.window_s))
        elapsed = timestamp - self._window_index * self.window_s
        estimate = self._estimate(elapsed)

        if estimate + cost <= self.limit + _EPSILON:
            self._current += cost
            return Decision(timestamp, True, 0.0, max(0.0, self.limit - estimate - cost))
        return Decision(
            timestamp,
            False,
            self._retry_after(elapsed, cost),
            max(0.0, self.limit - estimate),
        )

    def _advance(self, index: int) -> None:
        if self._window_index is None or index - self._window_index > 1:
            self._previous = 0.0
            self._current = 0.0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0.0
        self._window_index = index

    def _estimate(self, elapsed: float) -> float:
        return self._previous * (1.0 - elapsed / self.window_s) + self._current

    def _retry_after(self, elapsed: float, cost: float) -> float:
        headroom = self.limit - cost - self._current
        if headroom >= 0:
            # Wait for the previous window's weight to decay within this window.
            unlock = self.window_s * (1.0 - headroom / self._previous)
            return max(0.0, unlock - elapsed)
        # The current window alone is too full: wait into the next window,
        # where today's count becomes the decaying previous count.
        unlock = self.window_s * (1.0 - (self.limit - cost) / self._current)
        return (self.window_s - elapsed) + max(0.0, unlock)


def simulate(limiter: Limiter, trace: Iterable[float], cost: float = 1.0) -> SimulationResult:
    """Replay ``trace`` timestamps through ``limiter`` and summarise the outcome.

    The whole trace is validated before the limiter is touched, so an invalid
    trace leaves the limiter's state unchanged.
    """
    _require_positive("cost", cost)
    timestamps = [_require_timestamp(ts) for ts in trace]
    previous = limiter.last_timestamp
    for ts in timestamps:
        _require_monotonic(ts, previous)
        previous = ts

    decisions = tuple(limiter.request(ts, cost) for ts in timestamps)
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
