"""Deterministic rate-limit simulators for API quotas.

Two classic limiters are modelled, both driven entirely by caller-supplied
float timestamps (seconds) so simulations are reproducible and never read the
wall clock:

* :class:`TokenBucket` starts full with ``capacity`` tokens and refills
  continuously at ``rate_per_s``.  Each request costs one token, so bursts up
  to ``capacity`` are absorbed before the sustained rate applies.
* :class:`SlidingWindowCounter` keeps request counts for fixed windows aligned
  to multiples of ``window_s`` and estimates the rolling count as
  ``previous * (1 - elapsed_fraction) + current``.  A request is allowed while
  that estimate plus one stays within ``limit``.

Denied requests consume no quota.  Every decision reports ``retry_after_s``,
the shortest wait after which the same request would be allowed (``0.0`` when
allowed), and ``remaining``, the quota left after the decision.

:func:`simulate` replays a trace of timestamps through a limiter and returns
per-request decisions plus aggregate rejection statistics.  Invalid
parameters, non-finite timestamps and timestamps that go backwards raise
``ValueError`` before any state is changed.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

# Tolerance absorbing float rounding in refill and window-weight arithmetic,
# e.g. 0.3 - 0.2 seconds at 10 tokens/s yielding 0.9999999999999998 tokens.
_EPS = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of one request."""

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
    max_retry_after_s: float


class Limiter(Protocol):
    def acquire(self, timestamp: float) -> Decision: ...


def _positive(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite positive number")
    return float(value)


def _timestamp(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    if not math.isfinite(value):
        raise ValueError("timestamp must be finite")
    return float(value)


def _check_monotonic(timestamp: float, last: float | None) -> None:
    if last is not None and timestamp < last:
        raise ValueError("timestamps must be non-decreasing")


class TokenBucket:
    """Token bucket holding up to ``capacity`` tokens refilled at ``rate_per_s``."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _positive(rate_per_s, "rate_per_s")
        self.capacity = _positive(capacity, "capacity")
        if self.capacity < 1:
            raise ValueError("capacity must hold at least one token")
        self.tokens = self.capacity
        self._last: float | None = None

    def acquire(self, timestamp: float) -> Decision:
        now = _timestamp(timestamp)
        _check_monotonic(now, self._last)
        if self._last is not None:
            elapsed = now - self._last
            self.tokens = min(self.capacity, self.tokens + elapsed * self.rate_per_s)
        self._last = now

        if self.tokens + _EPS >= 1:
            self.tokens = max(0.0, self.tokens - 1)
            return Decision(now, True, 0.0, self.tokens)
        retry_after = (1 - self.tokens) / self.rate_per_s
        return Decision(now, False, retry_after, self.tokens)


class SlidingWindowCounter:
    """Sliding-window counter allowing ``limit`` requests per ``window_s``."""

    def __init__(self, limit: int, window_s: float) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("limit must be a positive integer")
        self.limit = limit
        self.window_s = _positive(window_s, "window_s")
        self._window_index: int | None = None
        self._current = 0
        self._previous = 0
        self._last: float | None = None

    def _advance(self, now: float) -> None:
        index = math.floor(now / self.window_s)
        if self._window_index is None or index > self._window_index + 1:
            self._previous = 0
            self._current = 0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0
        self._window_index = index

    def acquire(self, timestamp: float) -> Decision:
        now = _timestamp(timestamp)
        _check_monotonic(now, self._last)
        self._last = now
        self._advance(now)

        window_start = self._window_index * self.window_s
        fraction = (now - window_start) / self.window_s
        estimate = self._previous * (1 - fraction) + self._current

        if estimate + 1 <= self.limit + _EPS:
            self._current += 1
            return Decision(now, True, 0.0, max(0.0, self.limit - estimate - 1))
        retry_after = self._retry_after(now, window_start)
        return Decision(now, False, retry_after, max(0.0, self.limit - estimate))

    def _retry_after(self, now: float, window_start: float) -> float:
        headroom = self.limit - 1
        if self._current <= headroom:
            # Wait inside this window until the previous window's weight decays.
            fraction = 1 - (headroom - self._current) / self._previous
            target = window_start + fraction * self.window_s
        else:
            # Wait for the next window, where the current count becomes the
            # decaying previous count.
            fraction = max(0.0, 1 - headroom / self._current)
            target = window_start + (1 + fraction) * self.window_s
        return max(0.0, target - now)


def simulate(limiter: Limiter, trace: Iterable[float]) -> SimulationResult:
    """Replay request ``trace`` timestamps through ``limiter``.

    The whole trace is validated before any request reaches the limiter, so an
    invalid trace leaves the limiter untouched.
    """
    timestamps = [_timestamp(value) for value in trace]
    for previous, current in zip(timestamps, timestamps[1:]):
        _check_monotonic(current, previous)

    decisions = tuple(limiter.acquire(now) for now in timestamps)
    total = len(decisions)
    allowed = sum(1 for decision in decisions if decision.allowed)
    rejected = total - allowed
    return SimulationResult(
        decisions=decisions,
        total=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / total if total else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
