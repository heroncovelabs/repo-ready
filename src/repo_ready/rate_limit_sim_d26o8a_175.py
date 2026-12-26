"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven purely by caller-supplied float
timestamps (seconds) so simulations are reproducible and never consult the
wall clock:

* ``TokenBucket`` -- a bucket of ``capacity`` tokens refilled continuously at
  ``rate_per_s``; each request consumes one token (or ``cost`` tokens).
* ``SlidingWindowCounter`` -- the classic approximation that weights the
  previous fixed window's count by how much of it still overlaps the sliding
  window ending at the request time.

``simulate`` replays a bursty trace through a limiter and returns per-request
decisions plus aggregate rejection statistics. Invalid parameters and
non-monotonic or non-finite timestamps fail closed with ``ValueError``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Protocol

# Tolerance absorbing float rounding when comparing token/request counts, so
# that e.g. waiting exactly ``retry_after_s`` is always enough to be allowed.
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

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


class Limiter(Protocol):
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


class _MonotonicClock:
    """Tracks the last seen timestamp and rejects time going backwards."""

    def __init__(self) -> None:
        self._last: float | None = None

    def advance(self, timestamp: float) -> float:
        ts = _require_timestamp(timestamp)
        if self._last is not None and ts < self._last:
            raise ValueError(f"timestamp {ts} precedes previous timestamp {self._last}")
        self._last = ts
        return ts


class TokenBucket:
    """Token bucket starting full, refilled continuously at ``rate_per_s``."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _require_positive("rate_per_s", rate_per_s)
        self.capacity = _require_positive("capacity", capacity)
        self._tokens = self.capacity
        self._updated_at: float | None = None
        self._clock = _MonotonicClock()

    @property
    def tokens(self) -> float:
        return self._tokens

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        cost = _require_positive("cost", cost)
        if cost > self.capacity:
            raise ValueError(f"cost {cost} exceeds capacity {self.capacity}")
        ts = self._clock.advance(timestamp)
        if self._updated_at is not None:
            refill = (ts - self._updated_at) * self.rate_per_s
            self._tokens = min(self.capacity, self._tokens + refill)
        self._updated_at = ts

        if self._tokens + _EPS >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(ts, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(ts, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter allowing ``limit`` requests per ``window_s``.

    Fixed windows are aligned to multiples of ``window_s``. The estimated
    usage at time ``t`` is ``prev * (1 - f) + curr`` where ``f`` is the
    fraction of the current fixed window already elapsed.
    """

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _require_positive("limit", limit)
        self.window_s = _require_positive("window_s", window_s)
        self._window_index: int | None = None
        self._prev_count = 0.0
        self._curr_count = 0.0
        self._clock = _MonotonicClock()

    def _roll(self, ts: float) -> None:
        index = math.floor(ts / self.window_s)
        if self._window_index is not None and index != self._window_index:
            adjacent = index == self._window_index + 1
            self._prev_count = self._curr_count if adjacent else 0.0
            self._curr_count = 0.0
        self._window_index = index

    def _estimate(self, ts: float) -> float:
        assert self._window_index is not None
        elapsed = (ts - self._window_index * self.window_s) / self.window_s
        return self._prev_count * (1.0 - elapsed) + self._curr_count

    def _retry_after(self, ts: float, cost: float) -> float:
        assert self._window_index is not None
        window_start = self._window_index * self.window_s
        budget = self.limit - cost
        if self._curr_count <= budget:
            # Wait for the previous window's weight to decay enough.
            fraction = 1.0 - (budget - self._curr_count) / self._prev_count
            target = window_start + fraction * self.window_s
        else:
            # The current window alone is over budget: wait into the next one,
            # where the current count becomes the decaying previous count.
            fraction = max(0.0, 1.0 - budget / self._curr_count)
            target = window_start + (1.0 + fraction) * self.window_s
        return max(0.0, target - ts)

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        cost = _require_positive("cost", cost)
        if cost > self.limit:
            raise ValueError(f"cost {cost} exceeds limit {self.limit}")
        ts = self._clock.advance(timestamp)
        self._roll(ts)

        estimate = self._estimate(ts)
        if estimate + cost <= self.limit + _EPS:
            self._curr_count += cost
            remaining = max(0.0, self.limit - estimate - cost)
            return Decision(ts, True, 0.0, remaining)
        remaining = max(0.0, self.limit - estimate)
        return Decision(ts, False, self._retry_after(ts, cost), remaining)


def _validate_trace(trace: Iterable[float]) -> list[float]:
    timestamps = [_require_timestamp(ts) for ts in trace]
    for previous, current in zip(timestamps, timestamps[1:]):
        if current < previous:
            raise ValueError(f"trace is not monotonic: {current} follows {previous}")
    return timestamps


def simulate(limiter: Limiter, trace: Iterable[float], cost: float = 1.0) -> SimulationResult:
    """Replay ``trace`` (non-decreasing timestamps) through ``limiter``.

    The whole trace is validated before any request is applied, so an invalid
    trace leaves the limiter untouched.
    """
    timestamps = _validate_trace(trace)
    cost = _require_positive("cost", cost)
    decisions = tuple(limiter.request(ts, cost) for ts in timestamps)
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
