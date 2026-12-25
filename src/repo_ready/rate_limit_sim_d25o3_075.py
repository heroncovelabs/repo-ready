"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven purely by caller-supplied float
timestamps (seconds) so that simulations are reproducible and never consult
the wall clock:

* :class:`TokenBucket` starts full at ``capacity`` tokens and refills
  continuously at ``rate_per_s`` tokens per second, capped at ``capacity``.
* :class:`SlidingWindowCounter` approximates a sliding window of length
  ``window_s`` by weighting the previous fixed window's count by the fraction
  of it still overlapping the sliding window, plus the current window's count.

Denied requests consume no quota.  :func:`simulate` replays a trace of
timestamps through a limiter and returns per-request decisions together with
aggregate rejection statistics.

Invalid parameters and non-monotonic or non-finite timestamps raise
``ValueError`` before any state is changed, so a bad input can never be
silently allowed.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Protocol

# Tolerance absorbing float rounding in refill arithmetic (e.g. 10/s * 0.1s).
_EPS = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request."""

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationStats:
    """Aggregate counts over a simulated trace."""

    total: int
    allowed: int
    denied: int
    rejection_rate: float
    max_retry_after_s: float


@dataclass(frozen=True)
class SimulationResult:
    decisions: tuple[Decision, ...]
    stats: SimulationStats


class Limiter(Protocol):
    @property
    def last_timestamp(self) -> float | None: ...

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


def _check_monotonic(previous: float | None, timestamp: float) -> None:
    if previous is not None and timestamp < previous:
        raise ValueError("timestamps must be non-decreasing")


class TokenBucket:
    """Token bucket of ``capacity`` tokens refilled at ``rate_per_s``."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _positive("rate_per_s", rate_per_s)
        self.capacity = _positive("capacity", capacity)
        self._tokens = self.capacity
        self._last: float | None = None

    @property
    def last_timestamp(self) -> float | None:
        return self._last

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        timestamp = _timestamp(timestamp)
        cost = _positive("cost", cost)
        if cost > self.capacity:
            raise ValueError("cost must not exceed capacity")
        _check_monotonic(self._last, timestamp)

        if self._last is not None:
            refilled = self._tokens + (timestamp - self._last) * self.rate_per_s
            self._tokens = min(self.capacity, refilled)
        self._last = timestamp

        if self._tokens + _EPS >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(timestamp, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(timestamp, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter allowing ``limit`` units per ``window_s``."""

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        self._window_start: float | None = None
        self._previous = 0.0
        self._current = 0.0
        self._last: float | None = None

    @property
    def last_timestamp(self) -> float | None:
        return self._last

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        timestamp = _timestamp(timestamp)
        cost = _positive("cost", cost)
        if cost > self.limit:
            raise ValueError("cost must not exceed limit")
        _check_monotonic(self._last, timestamp)

        self._advance(timestamp)
        self._last = timestamp
        elapsed = timestamp - self._window_start
        estimate = self._estimate(elapsed)

        if estimate + cost <= self.limit + _EPS:
            self._current += cost
            remaining = max(0.0, self.limit - (estimate + cost))
            return Decision(timestamp, True, 0.0, remaining)
        retry_after = self._retry_after(elapsed, estimate, cost)
        return Decision(timestamp, False, retry_after, max(0.0, self.limit - estimate))

    def _advance(self, timestamp: float) -> None:
        start = math.floor(timestamp / self.window_s) * self.window_s
        if self._window_start is None:
            self._window_start = start
        elif start > self._window_start:
            skipped = round((start - self._window_start) / self.window_s)
            self._previous = self._current if skipped == 1 else 0.0
            self._current = 0.0
            self._window_start = start

    def _estimate(self, elapsed: float) -> float:
        overlap = 1.0 - elapsed / self.window_s
        return self._previous * overlap + self._current

    def _retry_after(self, elapsed: float, estimate: float, cost: float) -> float:
        # Still inside the current window: the previous window's weight decays
        # linearly, so solve for when the estimate drops to ``limit - cost``.
        if self._current + cost <= self.limit + _EPS:
            excess = estimate + cost - self.limit
            return excess * self.window_s / self._previous
        # Otherwise wait for the next window, where the current count becomes
        # the decaying previous count.
        until_next = self.window_s - elapsed
        decay = self.window_s * (1.0 - (self.limit - cost) / self._current)
        return until_next + decay


def simulate(
    limiter: Limiter, timestamps: Iterable[float], cost: float = 1.0
) -> SimulationResult:
    """Replay ``timestamps`` through ``limiter`` and collect decisions.

    The whole trace is validated before any request is applied, so an invalid
    trace leaves the limiter untouched.
    """
    trace = [_timestamp(t) for t in timestamps]
    _positive("cost", cost)
    previous = limiter.last_timestamp
    for timestamp in trace:
        _check_monotonic(previous, timestamp)
        previous = timestamp

    decisions = tuple(limiter.request(t, cost) for t in trace)
    allowed = sum(1 for d in decisions if d.allowed)
    denied = len(decisions) - allowed
    stats = SimulationStats(
        total=len(decisions),
        allowed=allowed,
        denied=denied,
        rejection_rate=denied / len(decisions) if decisions else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
    return SimulationResult(decisions, stats)


def bursty_trace(
    burst_size: int, bursts: int, interval_s: float, start: float = 0.0
) -> Sequence[float]:
    """Return ``bursts`` groups of ``burst_size`` simultaneous timestamps.

    Bursts begin at ``start`` and are spaced ``interval_s`` seconds apart.
    """
    for name, value in (("burst_size", burst_size), ("bursts", bursts)):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    interval_s = _positive("interval_s", interval_s)
    start = _timestamp(start)
    return [start + i * interval_s for i in range(bursts) for _ in range(burst_size)]
