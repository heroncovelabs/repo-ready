"""Deterministic token-bucket and sliding-window-counter rate-limit simulators.

Both limiters are driven purely by explicit float timestamps (seconds) supplied
by the caller; they never read the wall clock, so replaying the same trace
always yields the same decisions.  Every request costs one unit of quota.

``TokenBucket`` starts full with ``capacity`` tokens and refills continuously
at ``rate_per_s`` tokens per second, capped at ``capacity``.

``SlidingWindowCounter`` keeps request counts for fixed windows aligned to
multiples of ``window_s`` and estimates the load of the trailing window as
``previous_count * (1 - elapsed / window_s) + current_count``.

Invalid parameters and timestamps that are non-finite or go backwards raise
``ValueError`` before any limiter state changes (fail-closed).
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

# Tolerance absorbing float error from accumulating many small refills, so
# e.g. ten 1 s steps at 0.1 tokens/s refill exactly one token.
_EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request."""

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationStats:
    """Aggregate rejection statistics for a simulated trace."""

    total: int
    allowed: int
    denied: int
    rejection_rate: float
    max_retry_after_s: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions plus aggregate statistics."""

    decisions: tuple[Decision, ...]
    stats: SimulationStats


class Limiter(Protocol):
    def check(self, timestamp: float) -> Decision: ...


def _require_positive(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return float(value)


def _require_timestamp(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    if not math.isfinite(value):
        raise ValueError("timestamp must be finite")
    return float(value)


def _check_monotonic(previous: float | None, timestamp: float) -> None:
    if previous is not None and timestamp < previous:
        raise ValueError("timestamps must be non-decreasing")


class TokenBucket:
    """Token bucket holding up to ``capacity`` tokens, refilled at ``rate_per_s``."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _require_positive("rate_per_s", rate_per_s)
        self.capacity = _require_positive("capacity", capacity)
        if self.capacity < 1:
            raise ValueError("capacity must be at least 1 to admit any request")
        self._tokens = self.capacity
        self._last: float | None = None

    def check(self, timestamp: float) -> Decision:
        """Refill up to ``timestamp`` and try to consume one token."""
        now = _require_timestamp(timestamp)
        _check_monotonic(self._last, now)
        if self._last is not None:
            refill = (now - self._last) * self.rate_per_s
            self._tokens = min(self.capacity, self._tokens + refill)
        self._last = now

        if self._tokens + _EPSILON >= 1:
            self._tokens = max(0.0, self._tokens - 1)
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (1 - self._tokens) / self.rate_per_s
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter admitting about ``limit`` requests per ``window_s``."""

    def __init__(self, limit: int, window_s: float) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer")
        self.limit = limit
        self.window_s = _require_positive("window_s", window_s)
        self._window_index: int | None = None
        self._previous = 0
        self._current = 0
        self._last: float | None = None

    def check(self, timestamp: float) -> Decision:
        """Roll windows forward to ``timestamp`` and try to admit one request."""
        now = _require_timestamp(timestamp)
        _check_monotonic(self._last, now)
        self._last = now
        self._roll(math.floor(now / self.window_s))

        window_start = self._window_index * self.window_s
        elapsed = now - window_start
        weight = 1 - elapsed / self.window_s
        estimate = self._previous * weight + self._current

        if estimate + 1 <= self.limit + _EPSILON:
            self._current += 1
            remaining = max(0.0, self.limit - (estimate + 1))
            return Decision(now, True, 0.0, remaining)
        remaining = max(0.0, self.limit - estimate)
        return Decision(now, False, self._retry_after(now, window_start), remaining)

    def _roll(self, index: int) -> None:
        if self._window_index is None or index > self._window_index + 1:
            self._previous = 0
            self._current = 0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0
        self._window_index = index

    def _retry_after(self, now: float, window_start: float) -> float:
        """Seconds until the estimate leaves room for one more request."""
        headroom = self.limit - self._current - 1
        if self._previous > 0 and headroom >= 0:
            # The previous window's weight decays enough within this window.
            elapsed = self.window_s * (1 - headroom / self._previous)
            return max(0.0, window_start + elapsed - now)
        # Wait for the next window, where the current count becomes the
        # decaying previous count (``_current`` > ``limit - 1`` here).
        next_start = window_start + self.window_s
        elapsed = self.window_s * max(0.0, 1 - (self.limit - 1) / self._current)
        return next_start + elapsed - now


def simulate(limiter: Limiter, trace: Iterable[float]) -> SimulationResult:
    """Run ``trace`` timestamps through ``limiter`` and collect decisions.

    The whole trace is validated before any request is applied, so an invalid
    trace raises ``ValueError`` without mutating the limiter.
    """
    timestamps = [_require_timestamp(value) for value in trace]
    for previous, current in zip(timestamps, timestamps[1:]):
        _check_monotonic(previous, current)

    decisions = tuple(limiter.check(timestamp) for timestamp in timestamps)
    allowed = sum(1 for decision in decisions if decision.allowed)
    denied = len(decisions) - allowed
    stats = SimulationStats(
        total=len(decisions),
        allowed=allowed,
        denied=denied,
        rejection_rate=denied / len(decisions) if decisions else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
    return SimulationResult(decisions, stats)
