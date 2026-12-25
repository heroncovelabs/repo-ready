"""Deterministic token-bucket and sliding-window-counter rate-limit simulators.

Both limiters are driven purely by explicit float timestamps (seconds) supplied
by the caller; no wall-clock is ever consulted, so replaying the same trace
always yields the same decisions.  Every request costs one unit of quota and
denied requests consume nothing.

``TokenBucket`` refills continuously at ``rate_per_s`` up to ``capacity`` and
starts full, so it absorbs bursts of up to ``capacity`` requests.

``SlidingWindowCounter`` approximates a rolling window of ``window_s`` seconds
by weighting the previous fixed window's count by its remaining overlap::

    estimate = previous * (1 - elapsed / window_s) + current

``simulate`` replays a trace of timestamps against a limiter and returns the
per-request decisions plus aggregate rejection statistics.  Invalid parameters
and non-monotonic timestamps fail closed with ``ValueError``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

# Absorbs float rounding so a request made exactly at ``retry_after_s`` passes.
EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request.

    ``retry_after_s`` is ``0.0`` for allowed requests, otherwise the minimum
    wait before an identical request would be allowed.  ``remaining`` is the
    quota left after this decision.
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
    """Result of :func:`simulate`."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


class Limiter(Protocol):
    def request(self, timestamp: float) -> Decision: ...


def _require_positive(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return float(value)


def _require_timestamp(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    if not math.isfinite(value):
        raise ValueError("timestamp must be finite")
    return float(value)


class _MonotonicClock:
    """Tracks the last seen timestamp and rejects time going backwards."""

    def __init__(self) -> None:
        self._last: float | None = None

    def advance(self, timestamp: float) -> float:
        now = _require_timestamp(timestamp)
        if self._last is not None and now < self._last:
            raise ValueError("timestamps must be non-decreasing")
        self._last = now
        return now


class TokenBucket:
    """Continuously refilling bucket that starts full."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _require_positive("rate_per_s", rate_per_s)
        self.capacity = _require_positive("capacity", capacity)
        if self.capacity < 1:
            raise ValueError("capacity must allow at least one request")
        self._tokens = self.capacity
        self._clock = _MonotonicClock()
        self._last_refill: float | None = None

    def request(self, timestamp: float) -> Decision:
        now = self._clock.advance(timestamp)
        if self._last_refill is not None:
            elapsed = now - self._last_refill
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate_per_s)
        self._last_refill = now

        if self._tokens + EPSILON >= 1:
            self._tokens = max(0.0, self._tokens - 1)
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (1 - self._tokens) / self.rate_per_s
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window-counter limiter over fixed windows aligned to t=0."""

    def __init__(self, limit: int, window_s: float) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer")
        self.limit = limit
        self.window_s = _require_positive("window_s", window_s)
        self._clock = _MonotonicClock()
        self._window_index: int | None = None
        self._previous = 0
        self._current = 0

    def _roll(self, now: float) -> int:
        index = math.floor(now / self.window_s)
        if self._window_index is None or index - self._window_index >= 2:
            self._previous = 0
            self._current = 0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0
        self._window_index = index
        return index

    def _estimate(self, elapsed: float) -> float:
        weight = 1 - elapsed / self.window_s
        return self._previous * weight + self._current

    def _retry_after(self, elapsed: float) -> float:
        if self._current + 1 <= self.limit:
            # Wait for the previous window's weight to decay enough.
            weight = (self.limit - self._current - 1) / self._previous
            return max(0.0, self.window_s * (1 - weight) - elapsed)
        # Current window is full: wait into the next one, where it decays.
        weight = (self.limit - 1) / self._current
        return (self.window_s - elapsed) + self.window_s * (1 - weight)

    def request(self, timestamp: float) -> Decision:
        now = self._clock.advance(timestamp)
        index = self._roll(now)
        elapsed = now - index * self.window_s
        estimate = self._estimate(elapsed)

        if estimate + 1 <= self.limit + EPSILON:
            self._current += 1
            remaining = max(0.0, self.limit - estimate - 1)
            return Decision(now, True, 0.0, remaining)
        remaining = max(0.0, self.limit - estimate)
        return Decision(now, False, self._retry_after(elapsed), remaining)


def simulate(limiter: Limiter, trace: Sequence[float]) -> SimulationResult:
    """Replay ``trace`` against ``limiter`` and aggregate the decisions.

    The whole trace is validated before any request is applied, so an invalid
    trace leaves the limiter untouched.
    """
    timestamps = [_require_timestamp(t) for t in trace]
    for earlier, later in zip(timestamps, timestamps[1:]):
        if later < earlier:
            raise ValueError("trace timestamps must be non-decreasing")

    decisions = tuple(limiter.request(t) for t in timestamps)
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
