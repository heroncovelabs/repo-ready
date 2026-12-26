"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven purely by caller-supplied float
timestamps (seconds) so that simulations are reproducible and never consult
the wall clock:

* ``TokenBucket`` refills ``rate_per_s`` tokens per second up to ``capacity``
  and admits a request when enough tokens are available.
* ``SlidingWindowCounter`` approximates a rolling window by weighting the
  previous fixed window's count by the fraction of it still inside the
  rolling window, and admits a request while the estimate stays within
  ``limit``.

``simulate_trace`` replays a trace of request timestamps through a limiter and
returns per-request decisions plus aggregate rejection statistics.  Invalid
parameters and non-monotonic timestamps fail closed with ``ValueError``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

# Tolerance for float comparisons so a request retried exactly at its
# ``retry_after_s`` is admitted despite rounding in refill arithmetic.
EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request against a limiter."""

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
    max_consecutive_rejections: int


class Limiter(Protocol):
    def allow(self, timestamp: float, cost: float = 1.0) -> Decision: ...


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

    def advance(self, timestamp: float) -> float:
        now = _require_timestamp(timestamp)
        if self._last is not None and now < self._last:
            raise ValueError("timestamps must be non-decreasing")
        self._last = now
        return now


class TokenBucket:
    """Token bucket that refills continuously at ``rate_per_s``."""

    def __init__(
        self, rate_per_s: float, capacity: float, initial_tokens: float | None = None
    ) -> None:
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

    def allow(self, timestamp: float, cost: float = 1.0) -> Decision:
        cost = _require_positive("cost", cost)
        if cost > self.capacity:
            raise ValueError("cost must not exceed capacity")
        now = self._clock.advance(timestamp)
        if self._last_refill is not None:
            elapsed = now - self._last_refill
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate_per_s)
        self._last_refill = now

        if self._tokens + EPSILON >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter admitting at most ``limit`` per ``window_s``."""

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _require_positive("limit", limit)
        self.window_s = _require_positive("window_s", window_s)
        self._clock = _MonotonicClock()
        self._window_start: float | None = None
        self._current = 0.0
        self._previous = 0.0

    def _roll(self, now: float) -> None:
        if self._window_start is None:
            self._window_start = math.floor(now / self.window_s) * self.window_s
            return
        windows_passed = math.floor((now - self._window_start) / self.window_s)
        if windows_passed >= 2:
            self._previous = 0.0
            self._current = 0.0
        elif windows_passed == 1:
            self._previous = self._current
            self._current = 0.0
        self._window_start += windows_passed * self.window_s

    def _estimate(self, now: float) -> float:
        assert self._window_start is not None
        elapsed_fraction = (now - self._window_start) / self.window_s
        return self._previous * (1.0 - elapsed_fraction) + self._current

    def _retry_after(self, now: float, cost: float) -> float:
        assert self._window_start is not None
        headroom = self.limit - self._current - cost
        if headroom >= 0 and self._previous > 0:
            # Wait for the previous window's weight to decay within this window.
            fraction = 1.0 - headroom / self._previous
            return max(0.0, self._window_start + fraction * self.window_s - now)
        # Wait for the next window, where the current count becomes "previous".
        next_start = self._window_start + self.window_s
        fraction = 0.0
        if self._current > 0:
            fraction = max(0.0, 1.0 - (self.limit - cost) / self._current)
        return next_start + fraction * self.window_s - now

    def allow(self, timestamp: float, cost: float = 1.0) -> Decision:
        cost = _require_positive("cost", cost)
        if cost > self.limit:
            raise ValueError("cost must not exceed limit")
        now = self._clock.advance(timestamp)
        self._roll(now)
        estimate = self._estimate(now)
        if estimate + cost <= self.limit + EPSILON:
            self._current += cost
            return Decision(now, True, 0.0, max(0.0, self.limit - estimate - cost))
        retry_after = self._retry_after(now, cost)
        return Decision(now, False, retry_after, max(0.0, self.limit - estimate))


def simulate_trace(
    limiter: Limiter, timestamps: Sequence[float], cost: float = 1.0
) -> SimulationResult:
    """Replay ``timestamps`` through ``limiter`` and aggregate the decisions.

    The whole trace is validated before any request is applied, so an invalid
    trace leaves the limiter untouched.
    """
    if isinstance(timestamps, (str, bytes)) or not isinstance(timestamps, Sequence):
        raise ValueError("timestamps must be a sequence of numbers")
    validated = [_require_timestamp(ts) for ts in timestamps]
    if any(later < earlier for earlier, later in zip(validated, validated[1:])):
        raise ValueError("timestamps must be non-decreasing")
    _require_positive("cost", cost)

    decisions: list[Decision] = []
    streak = 0
    max_streak = 0
    for ts in validated:
        decision = limiter.allow(ts, cost)
        decisions.append(decision)
        streak = 0 if decision.allowed else streak + 1
        max_streak = max(max_streak, streak)

    total = len(decisions)
    allowed = sum(1 for d in decisions if d.allowed)
    rejected = total - allowed
    return SimulationResult(
        decisions=tuple(decisions),
        total=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / total if total else 0.0,
        max_consecutive_rejections=max_streak,
    )
