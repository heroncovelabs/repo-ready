"""Deterministic rate-limit simulators for API quotas.

Two classic limiters are modelled, both driven purely by explicit float
timestamps (seconds) supplied by the caller, so results never depend on the
wall clock:

* :class:`TokenBucket` holds up to ``capacity`` tokens and refills
  continuously at ``rate_per_s``.  Bursts up to ``capacity`` are absorbed.
* :class:`SlidingWindowCounter` approximates a rolling window by weighting the
  previous fixed window's count by how much of it still overlaps the rolling
  window, plus the current fixed window's count.

:func:`simulate` replays a request trace through a limiter and returns
per-request decisions together with aggregate rejection statistics.

All invalid input fails closed with ``ValueError``: non-positive or
non-finite rates, capacities, limits and windows, request costs that could
never be admitted, and timestamps that move backwards.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

# Tolerance absorbing float rounding (e.g. 0.1 s * 10 tokens/s) at boundaries.
_EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``retry_after_s`` is ``0.0`` for allowed requests; for denied requests it
    is the minimum wait after which the same request would be admitted,
    assuming no other traffic.  ``remaining`` is the capacity left after the
    decision (tokens for a bucket, request budget for a window).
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


class Limiter(Protocol):
    def request(self, timestamp: float, cost: float = 1.0) -> Decision: ...


def _positive(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return float(value)


def _timestamp(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    if not math.isfinite(value):
        raise ValueError("timestamp must be finite")
    return float(value)


class _MonotonicClock:
    """Tracks the last timestamp seen and rejects any that go backwards."""

    def __init__(self) -> None:
        self._last: float | None = None

    def advance(self, timestamp: float) -> float:
        now = _timestamp(timestamp)
        if self._last is not None and now < self._last:
            raise ValueError("timestamps must be non-decreasing")
        self._last = now
        return now


class TokenBucket:
    """Token bucket that starts full with ``capacity`` tokens."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _positive("rate_per_s", rate_per_s)
        self.capacity = _positive("capacity", capacity)
        self._tokens = self.capacity
        self._updated: float | None = None
        self._clock = _MonotonicClock()

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        cost = _positive("cost", cost)
        if cost > self.capacity:
            raise ValueError("cost exceeds capacity and could never be admitted")
        now = self._clock.advance(timestamp)
        if self._updated is not None:
            refill = (now - self._updated) * self.rate_per_s
            self._tokens = min(self.capacity, self._tokens + refill)
        self._updated = now

        if self._tokens + _EPSILON >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter admitting about ``limit`` cost per ``window_s``."""

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        self._window_index: int | None = None
        self._previous = 0.0
        self._current = 0.0
        self._clock = _MonotonicClock()

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        cost = _positive("cost", cost)
        if cost > self.limit:
            raise ValueError("cost exceeds limit and could never be admitted")
        now = self._clock.advance(timestamp)
        self._roll(math.floor(now / self.window_s))

        elapsed = now - self._window_index * self.window_s
        estimate = self._previous * (1.0 - elapsed / self.window_s) + self._current
        if estimate + cost <= self.limit + _EPSILON:
            self._current += cost
            remaining = max(0.0, self.limit - estimate - cost)
            return Decision(now, True, 0.0, remaining)
        retry_after = self._retry_after(elapsed, cost)
        return Decision(now, False, retry_after, max(0.0, self.limit - estimate))

    def _roll(self, index: int) -> None:
        if self._window_index is None or index - self._window_index > 1:
            self._previous = 0.0
            self._current = 0.0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0.0
        self._window_index = index

    def _retry_after(self, elapsed: float, cost: float) -> float:
        # Within this window the estimate decays as the previous window's
        # weight shrinks; solve previous * (1 - e / W) <= slack for e.
        slack = self.limit - cost - self._current
        if slack >= 0:
            admit_at = self.window_s * (1.0 - slack / self._previous)
            return max(0.0, admit_at - elapsed)
        # Otherwise wait for the next window, where the current count becomes
        # the decaying previous count: current * (1 - e / W) <= limit - cost.
        admit_at = self.window_s * (1.0 - (self.limit - cost) / self._current)
        return (self.window_s - elapsed) + max(0.0, admit_at)


def simulate(limiter: Limiter, trace: Iterable[float], cost: float = 1.0) -> SimulationResult:
    """Replay request ``trace`` (timestamps in seconds) through ``limiter``.

    The whole trace is validated before any request is applied, so a
    malformed or non-monotonic trace raises ``ValueError`` without mutating
    the limiter.
    """
    timestamps = [_timestamp(value) for value in trace]
    if any(later < earlier for earlier, later in zip(timestamps, timestamps[1:])):
        raise ValueError("trace timestamps must be non-decreasing")
    _positive("cost", cost)

    decisions = tuple(limiter.request(timestamp, cost) for timestamp in timestamps)
    allowed = sum(1 for decision in decisions if decision.allowed)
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
