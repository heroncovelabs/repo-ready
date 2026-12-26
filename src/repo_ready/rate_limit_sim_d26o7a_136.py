"""Deterministic rate-limit simulators for API quotas.

Two classic limiters are provided, both driven purely by explicit float
timestamps (seconds) supplied by the caller, so results never depend on the
wall clock and replaying a trace always yields the same decisions:

* :class:`TokenBucket` refills ``rate_per_s`` tokens per second up to
  ``capacity`` and lets bursts of up to ``capacity`` requests through at once.
* :class:`SlidingWindowCounter` approximates a sliding window of ``window_s``
  seconds by weighting the previous fixed window's count by the fraction of it
  still covered by the sliding window, and admits at most ``limit`` requests.

:func:`simulate` replays a trace of timestamps through a limiter and returns
per-request decisions plus aggregate rejection statistics.  Invalid
parameters and non-monotonic or non-finite timestamps raise ``ValueError``
rather than being silently admitted.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

# Tolerance absorbing float rounding so a request retried exactly after
# ``retry_after_s`` is admitted.
_EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of one request: admitted or not, when to retry, quota left."""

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


class Limiter(Protocol):
    def request(self, now: float, cost: float = 1.0) -> Decision: ...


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


class _MonotonicClock:
    """Tracks the last seen timestamp and rejects time going backwards."""

    def __init__(self) -> None:
        self._last: float | None = None

    def advance(self, now: float) -> float:
        now = _require_timestamp(now)
        if self._last is not None and now < self._last:
            raise ValueError("timestamps must be non-decreasing")
        self._last = now
        return now


class TokenBucket:
    """Token bucket holding up to ``capacity`` tokens, refilled continuously."""

    def __init__(self, rate_per_s: float, capacity: float, initial_tokens: float | None = None) -> None:
        self.rate_per_s = _require_positive("rate_per_s", rate_per_s)
        self.capacity = _require_positive("capacity", capacity)
        if initial_tokens is None:
            self._tokens = self.capacity
        else:
            if isinstance(initial_tokens, bool) or not isinstance(initial_tokens, (int, float)):
                raise ValueError("initial_tokens must be a number")
            if not 0 <= initial_tokens <= self.capacity:
                raise ValueError("initial_tokens must be between 0 and capacity")
            self._tokens = float(initial_tokens)
        self._clock = _MonotonicClock()
        self._last_refill: float | None = None

    def request(self, now: float, cost: float = 1.0) -> Decision:
        """Try to take ``cost`` tokens at time ``now``."""
        cost = _require_positive("cost", cost)
        if cost > self.capacity:
            raise ValueError("cost must not exceed capacity")
        now = self._clock.advance(now)
        if self._last_refill is not None:
            elapsed = now - self._last_refill
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate_per_s)
        self._last_refill = now

        if self._tokens + _EPSILON >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter admitting at most ``limit`` cost per ``window_s``."""

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _require_positive("limit", limit)
        self.window_s = _require_positive("window_s", window_s)
        self._clock = _MonotonicClock()
        self._window_index: int | None = None
        self._current = 0.0
        self._previous = 0.0

    def request(self, now: float, cost: float = 1.0) -> Decision:
        """Try to admit ``cost`` units at time ``now``."""
        cost = _require_positive("cost", cost)
        if cost > self.limit:
            raise ValueError("cost must not exceed limit")
        now = self._clock.advance(now)
        self._roll(math.floor(now / self.window_s))

        window_start = self._window_index * self.window_s
        fraction = (now - window_start) / self.window_s
        estimate = self._previous * (1.0 - fraction) + self._current

        if estimate + cost <= self.limit + _EPSILON:
            self._current += cost
            return Decision(now, True, 0.0, max(0.0, self.limit - estimate - cost))
        retry_after = self._retry_after(now, window_start, cost)
        return Decision(now, False, retry_after, max(0.0, self.limit - estimate))

    def _roll(self, index: int) -> None:
        if self._window_index is None:
            self._window_index = index
        elif index == self._window_index + 1:
            self._previous, self._current = self._current, 0.0
            self._window_index = index
        elif index > self._window_index + 1:
            self._previous, self._current = 0.0, 0.0
            self._window_index = index

    def _retry_after(self, now: float, window_start: float, cost: float) -> float:
        # Within the current window the estimate only falls as the previous
        # window's weight decays; solve for the earliest fraction that fits.
        headroom = self.limit - self._current - cost
        if headroom >= 0 and self._previous > 0:
            fraction = 1.0 - headroom / self._previous
            return max(0.0, window_start + fraction * self.window_s - now)
        # Otherwise wait for the next window, where the current count becomes
        # the decaying previous count and the new current count is zero.
        next_start = window_start + self.window_s
        fraction = 1.0 - (self.limit - cost) / self._current if self._current > 0 else 0.0
        return next_start + max(0.0, fraction) * self.window_s - now


def simulate(limiter: Limiter, timestamps: Iterable[float], cost: float = 1.0) -> SimulationResult:
    """Replay ``timestamps`` through ``limiter``, each request costing ``cost``."""
    decisions = tuple(limiter.request(now, cost) for now in timestamps)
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
