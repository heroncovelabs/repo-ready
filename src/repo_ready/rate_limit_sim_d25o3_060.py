"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven purely by explicit float timestamps
(seconds) supplied by the caller -- no wall-clock calls are made:

* ``TokenBucket``: tokens refill continuously at ``rate_per_s`` up to
  ``capacity``; each request consumes ``cost`` tokens.
* ``SlidingWindowCounter``: the classic two-window approximation where the
  previous fixed window's count is weighted by how much of it still overlaps
  the sliding window ending at the request timestamp.

``simulate`` replays a request trace through a limiter and returns per-request
decisions plus aggregate rejection statistics. Invalid parameters and
non-monotonic timestamps fail closed with ``ValueError``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

# Absorbs float drift such as 3 * 0.1 == 0.30000000000000004 so that an exact
# refill is not denied by a rounding error.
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
    max_retry_after_s: float


class Limiter(Protocol):
    def request(self, timestamp: float, cost: float = 1.0) -> Decision: ...


def _positive(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return float(value)


def _timestamp(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"timestamp must be a number, got {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"timestamp must be finite, got {value!r}")
    return float(value)


def _check_monotonic(last: float | None, timestamp: float) -> None:
    if last is not None and timestamp < last:
        raise ValueError(f"timestamps must be non-decreasing: {timestamp!r} after {last!r}")


class TokenBucket:
    """Token bucket that starts full unless ``initial_tokens`` is given."""

    def __init__(
        self, rate_per_s: float, capacity: float, initial_tokens: float | None = None
    ) -> None:
        self.rate_per_s = _positive("rate_per_s", rate_per_s)
        self.capacity = _positive("capacity", capacity)
        if initial_tokens is None:
            tokens = self.capacity
        else:
            if isinstance(initial_tokens, bool) or not isinstance(initial_tokens, (int, float)):
                raise ValueError(f"initial_tokens must be a number, got {initial_tokens!r}")
            if not 0 <= initial_tokens <= self.capacity:
                raise ValueError("initial_tokens must be between 0 and capacity")
            tokens = float(initial_tokens)
        self.tokens = tokens
        self._last: float | None = None

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        timestamp = _timestamp(timestamp)
        cost = _positive("cost", cost)
        if cost > self.capacity:
            raise ValueError("cost exceeds capacity and could never be allowed")
        _check_monotonic(self._last, timestamp)

        if self._last is not None:
            elapsed = timestamp - self._last
            self.tokens = min(self.capacity, self.tokens + elapsed * self.rate_per_s)
        self._last = timestamp

        if self.tokens + _EPSILON >= cost:
            self.tokens = max(0.0, self.tokens - cost)
            return Decision(timestamp, True, 0.0, self.tokens)
        retry_after = (cost - self.tokens) / self.rate_per_s
        return Decision(timestamp, False, retry_after, self.tokens)


class SlidingWindowCounter:
    """Sliding-window counter allowing ``limit`` units per ``window_s`` seconds."""

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        self._window_index: int | None = None
        self._current = 0.0
        self._previous = 0.0
        self._last: float | None = None

    def _advance(self, timestamp: float) -> None:
        index = math.floor(timestamp / self.window_s)
        if self._window_index is None or index - self._window_index >= 2:
            self._previous = 0.0
            self._current = 0.0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0.0
        self._window_index = index

    def _estimate(self, timestamp: float) -> float:
        assert self._window_index is not None
        elapsed = timestamp - self._window_index * self.window_s
        overlap = max(0.0, 1.0 - elapsed / self.window_s)
        return self._previous * overlap + self._current

    def _retry_after(self, timestamp: float, cost: float) -> float:
        assert self._window_index is not None
        window_start = self._window_index * self.window_s
        budget = self.limit - cost
        if self._current <= budget:
            # The previous window's weight decays linearly; it reaches the budget
            # within this window or, at the latest, at the next window boundary.
            fraction = 1.0 - (budget - self._current) / self._previous
            return max(0.0, window_start + min(fraction, 1.0) * self.window_s - timestamp)
        # The current count alone is over budget: wait until it, as the next
        # window's "previous" count, has decayed enough.
        fraction = 1.0 - budget / self._current
        return window_start + (1.0 + fraction) * self.window_s - timestamp

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        timestamp = _timestamp(timestamp)
        cost = _positive("cost", cost)
        if cost > self.limit:
            raise ValueError("cost exceeds limit and could never be allowed")
        _check_monotonic(self._last, timestamp)
        self._last = timestamp

        self._advance(timestamp)
        estimate = self._estimate(timestamp)
        if estimate + cost <= self.limit + _EPSILON:
            self._current += cost
            return Decision(timestamp, True, 0.0, max(0.0, self.limit - estimate - cost))
        retry_after = self._retry_after(timestamp, cost)
        return Decision(timestamp, False, retry_after, max(0.0, self.limit - estimate))


def simulate(limiter: Limiter, timestamps: Sequence[float], cost: float = 1.0) -> SimulationResult:
    """Replay ``timestamps`` through ``limiter`` (mutating its state).

    The whole trace is validated before any request is applied, so an invalid
    trace leaves the limiter untouched.
    """
    trace = [_timestamp(t) for t in timestamps]
    for previous, current in zip(trace, trace[1:]):
        _check_monotonic(previous, current)
    _positive("cost", cost)

    decisions = tuple(limiter.request(t, cost) for t in trace)
    allowed = sum(1 for d in decisions if d.allowed)
    rejected = len(decisions) - allowed
    return SimulationResult(
        decisions=decisions,
        total=len(decisions),
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / len(decisions) if decisions else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
