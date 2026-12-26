"""Deterministic rate-limit simulators for API quotas.

Both limiters are driven purely by caller-supplied float timestamps (seconds);
no wall-clock calls are made, so a given trace always yields the same
decisions. Invalid parameters and non-monotonic timestamps fail closed with
``ValueError``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Protocol, Tuple

# Tolerance absorbing float drift in refill arithmetic (e.g. 3 * 0.1 != 0.3).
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
    """Per-request decisions plus aggregate rejection stats for a trace."""

    decisions: Tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float


class RateLimiter(Protocol):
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
            raise ValueError(
                f"timestamps must be non-decreasing: {ts} < {self._last}"
            )
        self._last = ts
        return ts


class TokenBucket:
    """Token bucket refilled continuously at ``rate_per_s`` up to ``capacity``.

    The bucket starts full, so a burst of up to ``capacity`` requests is
    absorbed immediately.
    """

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _require_positive("rate_per_s", rate_per_s)
        self.capacity = _require_positive("capacity", capacity)
        self._tokens = self.capacity
        self._clock = _MonotonicClock()
        self._last_refill: float | None = None

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        cost = _require_positive("cost", cost)
        if cost > self.capacity:
            raise ValueError(f"cost {cost} exceeds capacity {self.capacity}")
        ts = self._clock.advance(timestamp)
        self._refill(ts)

        if self._tokens + _EPS >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(ts, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(ts, False, retry_after, self._tokens)

    def _refill(self, ts: float) -> None:
        if self._last_refill is not None:
            elapsed = ts - self._last_refill
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate_per_s)
        self._last_refill = ts


class SlidingWindowCounter:
    """Sliding-window counter allowing ``limit`` units per ``window_s``.

    Counts are kept for fixed windows aligned to multiples of ``window_s``.
    The usage estimate weights the previous window by the fraction of it
    still overlapping the sliding window ending at the request time.
    """

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _require_positive("limit", limit)
        self.window_s = _require_positive("window_s", window_s)
        self._clock = _MonotonicClock()
        self._window_index: int | None = None
        self._current = 0.0
        self._previous = 0.0

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        cost = _require_positive("cost", cost)
        if cost > self.limit:
            raise ValueError(f"cost {cost} exceeds limit {self.limit}")
        ts = self._clock.advance(timestamp)
        self._roll(ts)

        window_start = self._window_index * self.window_s
        elapsed = ts - window_start
        estimate = self._estimate(elapsed)
        if estimate + cost <= self.limit + _EPS:
            self._current += cost
            return Decision(ts, True, 0.0, max(0.0, self.limit - estimate - cost))
        retry_after = self._retry_after(window_start, ts, cost)
        return Decision(ts, False, retry_after, max(0.0, self.limit - estimate))

    def _roll(self, ts: float) -> None:
        index = math.floor(ts / self.window_s)
        if self._window_index is None:
            self._window_index = index
        elif index == self._window_index + 1:
            self._previous, self._current = self._current, 0.0
        elif index > self._window_index + 1:
            self._previous, self._current = 0.0, 0.0
        self._window_index = index

    def _estimate(self, elapsed: float) -> float:
        overlap = 1.0 - elapsed / self.window_s
        return self._previous * overlap + self._current

    def _retry_after(self, window_start: float, ts: float, cost: float) -> float:
        # Earliest offset within the current window where the decaying
        # previous-window weight frees enough room for ``cost``.
        headroom = self.limit - self._current - cost
        if self._previous > 0 and headroom >= 0:
            offset = self.window_s * (1.0 - headroom / self._previous)
            if offset < self.window_s:
                return max(0.0, window_start + offset - ts)
        # Otherwise wait into the next window, where the current count becomes
        # the decaying previous count (cost <= limit guarantees a solution).
        next_start = window_start + self.window_s
        offset = 0.0
        if self._current > 0:
            offset = max(0.0, self.window_s * (1.0 - (self.limit - cost) / self._current))
        return next_start + offset - ts


def simulate(limiter: RateLimiter, trace: Iterable[float]) -> SimulationResult:
    """Run a trace of request timestamps through ``limiter``.

    The whole trace is validated before any request is applied so an invalid
    trace leaves the limiter state untouched.
    """
    timestamps = [_require_timestamp(ts) for ts in trace]
    for earlier, later in zip(timestamps, timestamps[1:]):
        if later < earlier:
            raise ValueError(
                f"trace timestamps must be non-decreasing: {later} < {earlier}"
            )

    decisions = tuple(limiter.request(ts) for ts in timestamps)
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
