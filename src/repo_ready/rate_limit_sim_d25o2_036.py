"""Deterministic rate-limit simulators for API quotas.

Two classic limiters are modelled, both driven purely by caller-supplied float
timestamps (seconds) so simulations are reproducible and never consult the
wall clock:

* :class:`TokenBucket` starts full at ``capacity`` tokens and refills
  continuously at ``rate`` tokens per second, so bursts up to ``capacity`` are
  absorbed and the long-run throughput is bounded by ``rate``.
* :class:`SlidingWindowCounter` keeps request counts for the current and the
  previous fixed window and estimates the sliding-window load as
  ``previous * (1 - elapsed / window_s) + current``.

:func:`simulate` replays a request trace against a limiter and returns the
per-request decisions together with aggregate rejection statistics.

Invalid parameters and non-monotonic timestamps fail closed with
``ValueError`` before any limiter state is changed.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Union

# Tolerance for float comparisons so that retrying exactly ``retry_after_s``
# later is admitted despite rounding in the refill arithmetic.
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
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions and aggregate statistics for a trace."""

    decisions: tuple[Decision, ...]
    stats: SimulationStats


def _require_positive(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return number


def _require_timestamp(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("timestamp must be finite")
    return number


class _Limiter:
    """Shared monotonic-clock bookkeeping."""

    def __init__(self) -> None:
        self._last_timestamp: float | None = None

    def _check_monotonic(self, timestamp: object) -> float:
        now = _require_timestamp(timestamp)
        if self._last_timestamp is not None and now < self._last_timestamp:
            raise ValueError("timestamps must be non-decreasing")
        return now

    def allow(self, timestamp: float) -> Decision:
        raise NotImplementedError


class TokenBucket(_Limiter):
    """Token bucket holding up to ``capacity`` tokens refilled at ``rate``/s."""

    def __init__(self, rate: float, capacity: float) -> None:
        super().__init__()
        self.rate = _require_positive("rate", rate)
        self.capacity = _require_positive("capacity", capacity)
        self._tokens = self.capacity

    def allow(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Try to spend ``cost`` tokens at ``timestamp``."""
        now = self._check_monotonic(timestamp)
        cost = _require_positive("cost", cost)
        if cost > self.capacity:
            raise ValueError("cost must not exceed capacity")
        if self._last_timestamp is not None:
            elapsed = now - self._last_timestamp
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate)
        self._last_timestamp = now

        if self._tokens + _EPSILON >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter(_Limiter):
    """Sliding-window counter admitting ``limit`` requests per ``window_s``."""

    def __init__(self, limit: float, window_s: float) -> None:
        super().__init__()
        self.limit = _require_positive("limit", limit)
        if self.limit < 1:
            raise ValueError("limit must be at least 1")
        self.window_s = _require_positive("window_s", window_s)
        self._window_start: float | None = None
        self._current = 0
        self._previous = 0

    def _advance(self, now: float) -> None:
        start = math.floor(now / self.window_s) * self.window_s
        if self._window_start is None:
            self._window_start = start
        elif start > self._window_start:
            windows_passed = round((start - self._window_start) / self.window_s)
            self._previous = self._current if windows_passed == 1 else 0
            self._current = 0
            self._window_start = start

    def _estimate(self, elapsed: float) -> float:
        weight = 1.0 - elapsed / self.window_s
        return self._previous * weight + self._current

    def allow(self, timestamp: float) -> Decision:
        """Try to admit one request at ``timestamp``."""
        now = self._check_monotonic(timestamp)
        self._advance(now)
        self._last_timestamp = now
        assert self._window_start is not None
        elapsed = now - self._window_start

        estimate = self._estimate(elapsed)
        if estimate + 1 <= self.limit + _EPSILON:
            self._current += 1
            return Decision(now, True, 0.0, max(0.0, self.limit - estimate - 1))
        retry_after = self._retry_after(elapsed)
        return Decision(now, False, retry_after, max(0.0, self.limit - estimate))

    def _retry_after(self, elapsed: float) -> float:
        # The estimate decays linearly while the previous window slides out:
        # find the earliest elapsed time e with previous*(1 - e/w) + current + 1
        # <= limit, falling back to the next window if none exists in this one.
        w = self.window_s
        if self._previous > 0:
            needed = w * (1.0 - (self.limit - self._current - 1) / self._previous)
            if needed < w:
                return max(0.0, needed - elapsed)
        # In the next window the current count becomes the previous one.
        next_needed = w * (1.0 - (self.limit - 1) / self._current) if self._current else 0.0
        return (w - elapsed) + max(0.0, next_needed)


Limiter = Union[TokenBucket, SlidingWindowCounter]


def simulate(limiter: Limiter, timestamps: Iterable[float]) -> SimulationResult:
    """Replay request ``timestamps`` against ``limiter``.

    The whole trace is validated (finite, non-decreasing, and not earlier than
    the limiter's last observed timestamp) before any request is applied, so an
    invalid trace leaves the limiter untouched.
    """
    trace = [_require_timestamp(value) for value in timestamps]
    previous = limiter._last_timestamp
    for now in trace:
        if previous is not None and now < previous:
            raise ValueError("trace timestamps must be non-decreasing")
        previous = now

    decisions = tuple(limiter.allow(now) for now in trace)
    allowed = sum(1 for decision in decisions if decision.allowed)
    rejected = len(decisions) - allowed
    stats = SimulationStats(
        total=len(decisions),
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / len(decisions) if decisions else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
    return SimulationResult(decisions, stats)
