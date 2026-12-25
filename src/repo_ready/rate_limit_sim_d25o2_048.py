"""Deterministic token-bucket and sliding-window-counter rate-limit simulators.

Both limiters are driven by explicit float timestamps (seconds) supplied by the
caller; no wall clock is ever read, so a given trace always produces the same
decisions.  Every request costs one unit of quota.

``TokenBucket(rate_per_s, capacity)`` starts full and refills continuously at
``rate_per_s`` tokens per second up to ``capacity``.

``SlidingWindowCounter(limit, window_s)`` keeps request counts for fixed
windows aligned to multiples of ``window_s`` and estimates the rolling count as
``previous * (1 - elapsed_fraction) + current``.

``simulate(limiter, timestamps)`` replays a trace and returns per-request
decisions plus aggregate rejection statistics.  Invalid parameters, non-finite
or negative timestamps and timestamps that move backwards raise ``ValueError``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

# Tolerance absorbing float rounding so a retry at ``t + retry_after_s`` is
# allowed even when the refill arithmetic lands a hair below the threshold.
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
    denied: int
    rejection_rate: float
    max_retry_after_s: float


class Limiter(Protocol):
    def acquire(self, timestamp: float) -> Decision: ...


def _require_positive(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return float(value)


def _require_timestamp(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    if not math.isfinite(value) or value < 0:
        raise ValueError("timestamp must be a finite non-negative number")
    return float(value)


class _MonotonicClock:
    """Tracks the last seen timestamp and rejects time moving backwards."""

    def __init__(self) -> None:
        self._last: float | None = None

    def advance(self, timestamp: float) -> float:
        now = _require_timestamp(timestamp)
        if self._last is not None and now < self._last:
            raise ValueError("timestamps must be non-decreasing")
        self._last = now
        return now


class TokenBucket:
    """Token bucket that starts full and refills at ``rate_per_s``."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _require_positive("rate_per_s", rate_per_s)
        self.capacity = _require_positive("capacity", capacity)
        if self.capacity < 1:
            raise ValueError("capacity must allow at least one request")
        self._tokens = self.capacity
        self._clock = _MonotonicClock()
        self._last_refill: float | None = None

    def acquire(self, timestamp: float) -> Decision:
        now = self._clock.advance(timestamp)
        if self._last_refill is not None:
            elapsed = now - self._last_refill
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate_per_s)
        self._last_refill = now

        if self._tokens + _EPS >= 1:
            self._tokens = max(0.0, self._tokens - 1)
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (1 - self._tokens) / self.rate_per_s
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter allowing ``limit`` requests per ``window_s``."""

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _require_positive("limit", limit)
        self.window_s = _require_positive("window_s", window_s)
        if self.limit < 1:
            raise ValueError("limit must allow at least one request")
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

    def _retry_after(self, now: float, window_start: float) -> float:
        # Earliest point in this window where the previous count has decayed
        # enough to admit one more request.
        headroom = self.limit - self._current - 1
        if self._previous > 0 and headroom >= 0:
            fraction = 1 - headroom / self._previous
            return max(0.0, window_start + fraction * self.window_s - now)
        # Otherwise wait for the next window, where the current count becomes
        # the decaying previous count.
        next_start = window_start + self.window_s
        fraction = max(0.0, 1 - (self.limit - 1) / self._current)
        return next_start + fraction * self.window_s - now

    def acquire(self, timestamp: float) -> Decision:
        now = self._clock.advance(timestamp)
        window_start = self._roll(now) * self.window_s
        elapsed_fraction = (now - window_start) / self.window_s
        estimate = self._previous * (1 - elapsed_fraction) + self._current

        if estimate + 1 <= self.limit + _EPS:
            self._current += 1
            return Decision(now, True, 0.0, max(0.0, self.limit - estimate - 1))
        retry_after = self._retry_after(now, window_start)
        return Decision(now, False, retry_after, max(0.0, self.limit - estimate))


def simulate(limiter: Limiter, timestamps: Iterable[float]) -> SimulationResult:
    """Replay ``timestamps`` through ``limiter`` and summarise the decisions.

    The whole trace is validated before any request is applied, so a malformed
    trace raises ``ValueError`` without mutating the limiter.
    """
    trace = [_require_timestamp(t) for t in timestamps]
    if any(later < earlier for earlier, later in zip(trace, trace[1:])):
        raise ValueError("timestamps must be non-decreasing")

    decisions = tuple(limiter.acquire(t) for t in trace)
    allowed = sum(1 for d in decisions if d.allowed)
    denied = len(decisions) - allowed
    return SimulationResult(
        decisions=decisions,
        total=len(decisions),
        allowed=allowed,
        denied=denied,
        rejection_rate=denied / len(decisions) if decisions else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
