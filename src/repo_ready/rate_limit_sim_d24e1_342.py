"""Deterministic rate-limit simulators for API quotas.

Two classic limiters are modelled, both driven purely by caller-supplied
float timestamps (seconds) so simulations are reproducible and never consult
the wall clock:

* :class:`TokenBucket` holds up to ``capacity`` tokens, refills continuously at
  ``rate_per_s`` and starts full, so bursts up to ``capacity`` are absorbed.
* :class:`SlidingWindowCounter` admits at most ``limit`` requests per
  ``window_s``, estimating the rolling count as the current fixed window's
  count plus the previous window's count weighted by its remaining overlap.

Every request costs one unit.  Each decision reports whether the request was
allowed, how long to wait before an identical request would be allowed
(``retry_after_s``), and the quota remaining afterwards.  :func:`simulate`
replays a whole trace and aggregates rejection statistics.

Invalid parameters and non-finite or decreasing timestamps fail closed with
:class:`ValueError` before any limiter state is changed.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

# Tolerance absorbing float drift in refill and weighting arithmetic.
_EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request."""

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions plus aggregate rejection statistics."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


class Limiter(Protocol):
    def request(self, timestamp: float) -> Decision: ...


def _positive(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return float(value)


def _timestamp(value: float, last: float | None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    if not math.isfinite(value):
        raise ValueError("timestamp must be finite")
    if last is not None and value < last:
        raise ValueError("timestamps must be non-decreasing")
    return float(value)


class TokenBucket:
    """Token bucket that starts full and refills continuously."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _positive("rate_per_s", rate_per_s)
        self.capacity = _positive("capacity", capacity)
        if self.capacity < 1:
            raise ValueError("capacity must be at least 1 to admit any request")
        self._tokens = self.capacity
        self._last: float | None = None

    def request(self, timestamp: float) -> Decision:
        now = _timestamp(timestamp, self._last)
        if self._last is not None:
            refilled = self._tokens + (now - self._last) * self.rate_per_s
            self._tokens = min(self.capacity, refilled)
        self._last = now

        if self._tokens + _EPSILON >= 1:
            self._tokens = max(0.0, self._tokens - 1)
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (1 - self._tokens) / self.rate_per_s
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter approximating a rolling ``limit`` per ``window_s``.

    Fixed windows are aligned to multiples of ``window_s`` from time zero.
    """

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _positive("limit", limit)
        if self.limit < 1:
            raise ValueError("limit must be at least 1 to admit any request")
        self.window_s = _positive("window_s", window_s)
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

    def _retry_after(self, elapsed: float) -> float:
        # Earliest wait after which one more request fits, assuming no other
        # traffic: either later in this window as the previous window's
        # weight decays, or in the next window once the current count becomes
        # the decaying previous one.
        headroom = self.limit - 1 - self._current
        if headroom + _EPSILON >= 0:
            needed = self.window_s * (1 - headroom / self._previous)
            return max(0.0, needed - elapsed)
        to_next = self.window_s - elapsed
        needed = self.window_s * (1 - (self.limit - 1) / self._current)
        return to_next + max(0.0, needed)

    def request(self, timestamp: float) -> Decision:
        now = _timestamp(timestamp, self._last)
        self._last = now
        self._advance(now)

        elapsed = now - self._window_index * self.window_s
        weight = max(0.0, 1 - elapsed / self.window_s)
        estimated = self._previous * weight + self._current

        if estimated + 1 <= self.limit + _EPSILON:
            self._current += 1
            remaining = max(0.0, self.limit - estimated - 1)
            return Decision(now, True, 0.0, remaining)
        remaining = max(0.0, self.limit - estimated)
        return Decision(now, False, self._retry_after(elapsed), remaining)


def simulate(limiter: Limiter, timestamps: Iterable[float]) -> SimulationResult:
    """Replay ``timestamps`` through ``limiter`` and aggregate the decisions.

    The whole trace is validated before the limiter sees any request, so an
    invalid trace leaves the limiter untouched.
    """
    trace: list[float] = []
    last: float | None = None
    for value in timestamps:
        last = _timestamp(value, last)
        trace.append(last)

    decisions = tuple(limiter.request(timestamp) for timestamp in trace)
    allowed = sum(1 for decision in decisions if decision.allowed)
    total = len(decisions)
    rejected = total - allowed
    return SimulationResult(
        decisions=decisions,
        total=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / total if total else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
