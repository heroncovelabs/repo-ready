"""Deterministic rate-limit simulators for API quotas.

Two classic limiters are provided, both driven purely by explicit float
timestamps (seconds) supplied by the caller, so simulations are reproducible
and never consult the wall clock:

* :class:`TokenBucket` starts full with ``capacity`` tokens and refills
  continuously at ``rate_per_s`` tokens per second, absorbing bursts up to
  its capacity.
* :class:`SlidingWindowCounter` approximates a sliding window by weighting
  the previous fixed window's count by how much of it still overlaps the
  sliding window, plus the current fixed window's count.  Windows are aligned
  to multiples of ``window_s`` starting at timestamp ``0``.

:func:`simulate` replays a request trace through a limiter and returns the
per-request decisions together with aggregate rejection statistics.

Invalid parameters and non-monotonic timestamps fail closed with
``ValueError`` before any limiter state is changed.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

# Tolerance absorbing float rounding when comparing token or request counts.
_EPS = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request.

    ``retry_after_s`` is ``0.0`` for allowed requests; for denied requests it
    is the minimum wait after which the same request would be allowed if no
    other requests arrive.  ``remaining`` is the capacity left after the
    decision (tokens for a bucket, requests for a sliding window).
    """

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
    denied: int
    rejection_rate: float
    max_retry_after_s: float


def _positive(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return float(value)


def _timestamp(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    if not math.isfinite(value) or value < 0:
        raise ValueError("timestamp must be a non-negative finite number")
    return float(value)


class _Limiter:
    """Shared timestamp and cost validation for the concrete limiters."""

    _limit: float

    def __init__(self) -> None:
        self._last: float | None = None

    def _check(self, now: float, cost: float) -> tuple[float, float]:
        now = _timestamp(now)
        cost = _positive("cost", cost)
        if self._last is not None and now < self._last:
            raise ValueError("timestamps must be non-decreasing")
        if cost > self._limit + _EPS:
            raise ValueError("cost exceeds limiter capacity and can never be allowed")
        return now, cost

    def allow(self, now: float, cost: float = 1.0) -> Decision:
        raise NotImplementedError


class TokenBucket(_Limiter):
    """Token bucket holding at most ``capacity`` tokens, refilled at ``rate_per_s``."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        super().__init__()
        self.rate_per_s = _positive("rate_per_s", rate_per_s)
        self.capacity = _positive("capacity", capacity)
        self._limit = self.capacity
        self._tokens = self.capacity

    def allow(self, now: float, cost: float = 1.0) -> Decision:
        """Decide whether a request of ``cost`` tokens at ``now`` is allowed."""
        now, cost = self._check(now, cost)
        if self._last is not None:
            refill = (now - self._last) * self.rate_per_s
            self._tokens = min(self.capacity, self._tokens + refill)
        self._last = now
        if self._tokens + _EPS >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter(_Limiter):
    """Sliding-window counter allowing ``limit`` request units per ``window_s``."""

    def __init__(self, limit: float, window_s: float) -> None:
        super().__init__()
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        self._limit = self.limit
        self._window_index = 0
        self._previous = 0.0
        self._current = 0.0

    def _advance(self, now: float) -> None:
        index = math.floor(now / self.window_s)
        if index == self._window_index + 1:
            self._previous, self._current = self._current, 0.0
        elif index > self._window_index + 1:
            self._previous, self._current = 0.0, 0.0
        self._window_index = index

    def _estimate(self, elapsed: float) -> float:
        weight = 1.0 - elapsed / self.window_s
        return self._previous * weight + self._current

    def allow(self, now: float, cost: float = 1.0) -> Decision:
        """Decide whether a request of ``cost`` units at ``now`` is allowed."""
        now, cost = self._check(now, cost)
        self._advance(now)
        self._last = now
        elapsed = now - self._window_index * self.window_s
        estimate = self._estimate(elapsed)
        if estimate + cost <= self.limit + _EPS:
            self._current += cost
            return Decision(now, True, 0.0, max(0.0, self.limit - estimate - cost))
        return Decision(now, False, self._retry_after(elapsed, cost), max(0.0, self.limit - estimate))

    def _retry_after(self, elapsed: float, cost: float) -> float:
        budget = self.limit - cost
        if self._current <= budget + _EPS:
            # The previous window's weight must decay within the current window.
            needed = self.window_s * (1.0 - (budget - self._current) / self._previous)
            return max(0.0, needed - elapsed)
        # Wait for the next window, where the current count becomes the
        # previous one and decays from full weight.
        until_next = self.window_s - elapsed
        needed = self.window_s * (1.0 - budget / self._current)
        return until_next + max(0.0, needed)


def simulate(limiter: _Limiter, trace: Iterable[float], cost: float = 1.0) -> SimulationResult:
    """Replay request ``trace`` timestamps through ``limiter``.

    The whole trace is validated before any request is processed, so an
    invalid trace leaves the limiter untouched.
    """
    timestamps = [_timestamp(t) for t in trace]
    if any(later < earlier for earlier, later in zip(timestamps, timestamps[1:])):
        raise ValueError("trace timestamps must be non-decreasing")
    decisions = tuple(limiter.allow(t, cost) for t in timestamps)
    allowed = sum(1 for d in decisions if d.allowed)
    total = len(decisions)
    denied = total - allowed
    return SimulationResult(
        decisions=decisions,
        total=total,
        allowed=allowed,
        denied=denied,
        rejection_rate=denied / total if total else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
