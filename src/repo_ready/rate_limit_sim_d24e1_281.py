"""Deterministic rate-limit simulators for API quotas.

Pure standard library.  Both limiters are driven only by the float
timestamps (in seconds) the caller passes in; nothing reads the wall clock,
so replaying the same trace always yields the same decisions.

:class:`TokenBucket`
    Holds up to ``capacity`` tokens and refills continuously at
    ``refill_rate`` tokens per second.  It starts full, so a burst of up to
    ``capacity`` requests is absorbed at once.  Each request costs one token.

:class:`SlidingWindowCounter`
    Allows ``limit`` requests per ``window_s`` seconds.  Windows are aligned
    to multiples of ``window_s``; the count of the previous window is weighted
    by how much of it still overlaps the sliding window ending at ``t``.

:func:`simulate` replays a trace of non-decreasing timestamps against a
limiter and returns one :class:`Decision` per request plus aggregate
:class:`SimulationStats`.

Invalid parameters, non-finite timestamps and timestamps that move backwards
raise :class:`ValueError` before any limiter state changes.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

# Absorbs float rounding so that a request made exactly ``retry_after_s``
# after a denial is allowed.
_EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationStats:
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


@dataclass(frozen=True)
class SimulationResult:
    decisions: tuple[Decision, ...]
    stats: SimulationStats


class Limiter(Protocol):
    def check(self, t: float) -> Decision: ...


def _positive(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite, got {value!r}")
    return float(value)


def _at_least_one(name: str, value: float) -> float:
    value = _positive(name, value)
    if value < 1:
        raise ValueError(f"{name} must be at least 1, got {value!r}")
    return value


def _timestamp(t: float, last: float | None) -> float:
    if isinstance(t, bool) or not isinstance(t, (int, float)):
        raise ValueError(f"timestamp must be a number, got {t!r}")
    if not math.isfinite(t):
        raise ValueError(f"timestamp must be finite, got {t!r}")
    if last is not None and t < last:
        raise ValueError(f"timestamps must be non-decreasing: {t!r} < {last!r}")
    return float(t)


class TokenBucket:
    def __init__(self, capacity: float, refill_rate: float) -> None:
        self.capacity = _at_least_one("capacity", capacity)
        self.refill_rate = _positive("refill_rate", refill_rate)
        self.tokens = self.capacity
        self._last: float | None = None

    def check(self, t: float) -> Decision:
        t = _timestamp(t, self._last)
        if self._last is not None:
            elapsed = t - self._last
            self.tokens = min(self.capacity, self.tokens + elapsed * self.refill_rate)
        self._last = t
        if self.tokens + _EPSILON >= 1:
            self.tokens = max(0.0, self.tokens - 1)
            return Decision(t, True, 0.0, self.tokens)
        retry_after_s = (1 - self.tokens) / self.refill_rate
        return Decision(t, False, retry_after_s, self.tokens)


class SlidingWindowCounter:
    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _at_least_one("limit", limit)
        self.window_s = _positive("window_s", window_s)
        self._window_index: int | None = None
        self._previous = 0
        self._current = 0
        self._last: float | None = None

    def check(self, t: float) -> Decision:
        t = _timestamp(t, self._last)
        self._last = t
        self._rotate(t)
        elapsed = max(0.0, t - self._window_index * self.window_s)
        weight = max(0.0, 1 - elapsed / self.window_s)
        used = self._previous * weight + self._current
        if used + 1 <= self.limit + _EPSILON:
            self._current += 1
            return Decision(t, True, 0.0, max(0.0, self.limit - used - 1))
        return Decision(t, False, self._retry_after(elapsed), max(0.0, self.limit - used))

    def _rotate(self, t: float) -> None:
        index = math.floor(t / self.window_s + _EPSILON)
        if self._window_index is None or index > self._window_index + 1:
            self._previous = 0
            self._current = 0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0
        self._window_index = index

    def _retry_after(self, elapsed: float) -> float:
        """Seconds until ``used + 1 <= limit`` given no further requests."""
        if self._current + 1 <= self.limit:
            # The previous window's weight must decay enough within this window.
            needed = self.window_s * (1 - (self.limit - self._current - 1) / self._previous)
            return max(0.0, needed - elapsed)
        # Wait for the next window, where this window's count becomes the
        # weighted previous count.
        needed = self.window_s * (1 - (self.limit - 1) / self._current)
        return (self.window_s - elapsed) + max(0.0, needed)


def simulate(limiter: Limiter, timestamps: Iterable[float]) -> SimulationResult:
    """Replay ``timestamps`` against ``limiter`` and summarise the outcome."""
    trace: list[float] = []
    last: float | None = None
    for t in timestamps:
        last = _timestamp(t, last)
        trace.append(last)

    decisions = tuple(limiter.check(t) for t in trace)
    allowed = sum(1 for d in decisions if d.allowed)
    rejected = len(decisions) - allowed
    stats = SimulationStats(
        total=len(decisions),
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / len(decisions) if decisions else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
    return SimulationResult(decisions, stats)
