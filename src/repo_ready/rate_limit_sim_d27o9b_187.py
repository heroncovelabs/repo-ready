"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven purely by explicit float timestamps
(seconds) supplied by the caller; no wall-clock is ever consulted:

* ``TokenBucket`` -- holds up to ``capacity`` tokens, refilled continuously at
  ``rate_per_s``.  The bucket starts full, so bursts up to ``capacity`` are
  absorbed immediately.  Each request costs one token.
* ``SlidingWindowCounter`` -- allows ``limit`` requests per ``window_s``
  seconds.  Windows are aligned to multiples of ``window_s``; the effective
  count is the previous window's count weighted by its remaining overlap plus
  the current window's count.

``simulate`` replays a trace of request timestamps against a limiter and
returns per-request decisions plus aggregate rejection statistics.  Invalid
parameters, non-finite timestamps and non-monotonic traces raise
``ValueError`` before any state is mutated.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

# Tolerance absorbing float rounding in refill arithmetic.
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
    """Per-request decisions and aggregate stats for a replayed trace."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


def _positive_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return float(value)


def _timestamp(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    if not math.isfinite(value):
        raise ValueError("timestamp must be finite")
    return float(value)


class TokenBucket:
    """Token-bucket limiter refilled continuously at ``rate_per_s``."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _positive_number(rate_per_s, "rate_per_s")
        self.capacity = _positive_number(capacity, "capacity")
        if self.capacity < 1:
            raise ValueError("capacity must be at least one token")
        self._tokens = self.capacity
        self._last: float | None = None

    def acquire(self, timestamp: float) -> Decision:
        now = _timestamp(timestamp)
        if self._last is not None:
            if now < self._last:
                raise ValueError("timestamps must be non-decreasing")
            refill = (now - self._last) * self.rate_per_s
            self._tokens = min(self.capacity, self._tokens + refill)
        self._last = now

        if self._tokens + EPSILON >= 1.0:
            self._tokens = max(0.0, self._tokens - 1.0)
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (1.0 - self._tokens) / self.rate_per_s
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window-counter limiter allowing ``limit`` requests per window."""

    def __init__(self, limit: int, window_s: float) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer")
        self.limit = limit
        self.window_s = _positive_number(window_s, "window_s")
        self._window_index: int | None = None
        self._previous = 0
        self._current = 0
        self._last: float | None = None

    def _roll(self, now: float) -> None:
        index = math.floor(now / self.window_s)
        if self._window_index is None or index > self._window_index + 1:
            self._previous = 0
            self._current = 0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0
        self._window_index = index

    def _estimate(self, now: float) -> float:
        start = self._window_index * self.window_s
        overlap = 1.0 - (now - start) / self.window_s
        return self._previous * overlap + self._current

    def _retry_after(self, now: float) -> float:
        start = self._window_index * self.window_s
        headroom = self.limit - 1 - self._current
        if headroom >= 0:
            # Wait within this window until the previous window's weight decays.
            fraction = 1.0 - headroom / self._previous
            return max(0.0, start + fraction * self.window_s - now)
        # Current window is full: wait into the next window, where this
        # window's count becomes the decaying previous count.
        fraction = max(0.0, 1.0 - (self.limit - 1) / self._current)
        return start + self.window_s + fraction * self.window_s - now

    def acquire(self, timestamp: float) -> Decision:
        now = _timestamp(timestamp)
        if self._last is not None and now < self._last:
            raise ValueError("timestamps must be non-decreasing")
        self._last = now
        self._roll(now)

        if self._estimate(now) + 1.0 <= self.limit + EPSILON:
            self._current += 1
            remaining = max(0.0, self.limit - self._estimate(now))
            return Decision(now, True, 0.0, remaining)
        remaining = max(0.0, self.limit - self._estimate(now))
        return Decision(now, False, self._retry_after(now), remaining)


def simulate(
    limiter: TokenBucket | SlidingWindowCounter, timestamps: Sequence[float]
) -> SimulationResult:
    """Replay ``timestamps`` against ``limiter`` and collect decisions."""
    trace = [_timestamp(value) for value in timestamps]
    for earlier, later in zip(trace, trace[1:]):
        if later < earlier:
            raise ValueError("timestamps must be non-decreasing")

    decisions = tuple(limiter.acquire(now) for now in trace)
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
