"""Deterministic rate-limit simulators for API quotas.

Both limiters are driven purely by caller-supplied float timestamps (seconds),
never by the wall clock, so a given trace always yields the same decisions.

* ``TokenBucket`` refills ``rate`` tokens per second up to ``capacity`` and
  starts full, so bursts up to ``capacity`` are absorbed immediately.
* ``SlidingWindowCounter`` approximates a rolling window of ``window_s``
  seconds by weighting the previous fixed window's count by how much of it
  still overlaps the rolling window.

Invalid parameters, non-finite or decreasing timestamps fail closed with
``ValueError`` before any limiter state is changed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Protocol

# Tolerance absorbing float drift from accumulating many small refills.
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
    max_retry_after_s: float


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
    if not math.isfinite(value):
        raise ValueError(f"timestamp must be finite, got {value!r}")
    return float(value)


def _snap(value: float) -> float:
    """Round values within float drift of an integer to that integer."""
    nearest = round(value)
    return float(nearest) if abs(value - nearest) <= _EPS else value


class TokenBucket:
    def __init__(self, rate: float, capacity: float) -> None:
        self.rate = _require_positive("rate", rate)
        self.capacity = _require_positive("capacity", capacity)
        self._tokens = self.capacity
        self._last: float | None = None

    def allow(self, timestamp: float, cost: float = 1.0) -> Decision:
        timestamp = _require_timestamp(timestamp)
        cost = _require_positive("cost", cost)
        if cost > self.capacity:
            raise ValueError(f"cost {cost} exceeds bucket capacity {self.capacity}")
        if self._last is not None and timestamp < self._last:
            raise ValueError(f"timestamp {timestamp} precedes previous {self._last}")

        if self._last is not None:
            refill = (timestamp - self._last) * self.rate
            self._tokens = _snap(min(self.capacity, self._tokens + refill))
        self._last = timestamp

        if self._tokens + _EPS >= cost:
            self._tokens = max(0.0, _snap(self._tokens - cost))
            return Decision(timestamp, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate
        return Decision(timestamp, False, retry_after, self._tokens)


class SlidingWindowCounter:
    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _require_positive("limit", limit)
        self.window_s = _require_positive("window_s", window_s)
        self._window_index: int | None = None
        self._current = 0.0
        self._previous = 0.0
        self._last: float | None = None

    def _advance(self, timestamp: float) -> None:
        index = math.floor(timestamp / self.window_s)
        if self._window_index is None or index - self._window_index > 1:
            self._previous = 0.0
            self._current = 0.0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0.0
        self._window_index = index

    def _estimate(self, elapsed: float) -> float:
        overlap = 1.0 - elapsed / self.window_s
        return _snap(self._previous * overlap + self._current)

    def allow(self, timestamp: float, cost: float = 1.0) -> Decision:
        timestamp = _require_timestamp(timestamp)
        cost = _require_positive("cost", cost)
        if cost > self.limit:
            raise ValueError(f"cost {cost} exceeds window limit {self.limit}")
        if self._last is not None and timestamp < self._last:
            raise ValueError(f"timestamp {timestamp} precedes previous {self._last}")

        self._advance(timestamp)
        self._last = timestamp
        window_start = self._window_index * self.window_s
        elapsed = timestamp - window_start
        estimate = self._estimate(elapsed)

        if estimate + cost <= self.limit + _EPS:
            self._current += cost
            return Decision(timestamp, True, 0.0, max(0.0, self.limit - estimate - cost))
        retry_after = self._retry_after(elapsed, cost)
        return Decision(timestamp, False, retry_after, max(0.0, self.limit - estimate))

    def _retry_after(self, elapsed: float, cost: float) -> float:
        # The previous window's weight decays linearly, so solve
        # previous * (1 - e / W) + current + cost <= limit for the earliest e.
        headroom = self.limit - cost - self._current
        if headroom >= 0 and self._previous > 0:
            target = self.window_s * (1.0 - headroom / self._previous)
            return max(0.0, target - elapsed)
        # Otherwise wait for the next window, where today's count decays instead.
        until_next = self.window_s - elapsed
        headroom = self.limit - cost
        if self._current > headroom:
            until_next += self.window_s * (1.0 - headroom / self._current)
        return until_next


def simulate(limiter: Limiter, trace: Iterable[float]) -> SimulationResult:
    """Run a request trace of non-decreasing timestamps through ``limiter``."""
    timestamps = [_require_timestamp(t) for t in trace]
    for earlier, later in zip(timestamps, timestamps[1:]):
        if later < earlier:
            raise ValueError(f"trace is not monotonic: {later} follows {earlier}")

    decisions = tuple(limiter.allow(t) for t in timestamps)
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
