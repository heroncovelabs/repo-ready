"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven purely by explicit float timestamps
(seconds) supplied by the caller; nothing here reads the wall clock:

* :class:`TokenBucket` starts full with ``capacity`` tokens and refills
  continuously at ``rate_per_s`` tokens per second, never exceeding capacity.
* :class:`SlidingWindowCounter` approximates a sliding window of ``window_s``
  seconds by weighting the previous fixed window's count by the fraction of it
  still overlapping the sliding window, plus the current window's count.
  Fixed windows are aligned to multiples of ``window_s`` starting at ``0.0``.

Each call to ``allow`` returns a :class:`Decision` with the allow/deny verdict,
the seconds to wait before an identical request would be allowed
(``retry_after_s``, ``0.0`` when allowed) and the remaining quota.  Denied
requests consume nothing.  :func:`simulate_trace` replays a whole trace of
timestamps and adds aggregate rejection statistics.

Invalid parameters, non-finite or decreasing timestamps fail closed with
:class:`ValueError` before any limiter state is changed.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

# Absolute tolerance absorbing float rounding in refill and window weighting,
# so e.g. ten refills of 0.1 tokens are enough for a 1-token request.
EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of one request presented to a limiter."""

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


def _check_monotonic(last: float | None, timestamp: float) -> None:
    if last is not None and timestamp < last:
        raise ValueError("timestamps must be non-decreasing")


class TokenBucket:
    """Token bucket holding at most ``capacity`` tokens, refilled continuously."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _require_positive("rate_per_s", rate_per_s)
        self.capacity = _require_positive("capacity", capacity)
        self._tokens = self.capacity
        self._last: float | None = None

    def allow(self, timestamp: float, cost: float = 1.0) -> Decision:
        t = _require_timestamp(timestamp)
        _check_monotonic(self._last, t)
        cost = _require_positive("cost", cost)
        if cost > self.capacity:
            raise ValueError("cost must not exceed capacity")

        if self._last is not None:
            refilled = self._tokens + (t - self._last) * self.rate_per_s
            self._tokens = min(self.capacity, refilled)
        self._last = t

        if self._tokens + EPSILON >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(t, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(t, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter allowing ``limit`` units per ``window_s`` seconds."""

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _require_positive("limit", limit)
        self.window_s = _require_positive("window_s", window_s)
        self._window_index: int | None = None
        self._previous = 0.0
        self._current = 0.0
        self._last: float | None = None

    def _advance(self, t: float) -> None:
        index = math.floor(t / self.window_s)
        if self._window_index is None or index > self._window_index + 1:
            self._previous = 0.0
            self._current = 0.0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0.0
        self._window_index = index

    def _estimate(self, t: float) -> float:
        assert self._window_index is not None
        start = self._window_index * self.window_s
        overlap = 1.0 - (t - start) / self.window_s
        return self._previous * overlap + self._current

    def _retry_after(self, t: float, cost: float) -> float:
        assert self._window_index is not None
        start = self._window_index * self.window_s
        # Still within the current window: wait for the previous window's
        # weight to decay enough.
        headroom = self.limit - self._current - cost
        if headroom >= 0 and self._previous > 0:
            fraction = 1.0 - headroom / self._previous
            if fraction < 1.0:
                return max(0.0, start + fraction * self.window_s - t)
        # Otherwise the current count becomes the decaying previous window.
        next_start = start + self.window_s
        fraction = 0.0
        if self._current > 0:
            fraction = max(0.0, 1.0 - (self.limit - cost) / self._current)
        return next_start + fraction * self.window_s - t

    def allow(self, timestamp: float, cost: float = 1.0) -> Decision:
        t = _require_timestamp(timestamp)
        _check_monotonic(self._last, t)
        cost = _require_positive("cost", cost)
        if cost > self.limit:
            raise ValueError("cost must not exceed limit")

        self._last = t
        self._advance(t)
        estimate = self._estimate(t)
        if estimate + cost <= self.limit + EPSILON:
            self._current += cost
            remaining = max(0.0, self.limit - estimate - cost)
            return Decision(t, True, 0.0, remaining)
        remaining = max(0.0, self.limit - estimate)
        return Decision(t, False, self._retry_after(t, cost), remaining)


def simulate_trace(limiter: Limiter, timestamps: Sequence[float]) -> SimulationResult:
    """Replay unit-cost requests at ``timestamps`` through ``limiter``.

    The whole trace is validated before the limiter is touched, so an invalid
    trace raises :class:`ValueError` without partially consuming quota.
    """
    previous: float | None = None
    for value in timestamps:
        t = _require_timestamp(value)
        _check_monotonic(previous, t)
        previous = t

    decisions = tuple(limiter.allow(t) for t in timestamps)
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
