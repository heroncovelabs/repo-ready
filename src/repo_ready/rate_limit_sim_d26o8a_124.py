"""Deterministic rate-limit simulators for API quotas.

Pure standard library.  Nothing here reads the wall clock: every decision is
driven by explicit float timestamps supplied by the caller, in seconds.

- :class:`TokenBucket` holds up to ``capacity`` tokens and refills continuously
  at ``rate_per_s`` tokens per second.  It starts full at ``start``, so a
  burst of up to ``capacity`` requests is absorbed at once.
- :class:`SlidingWindowCounter` allows at most ``limit`` requests in any
  trailing window of ``window_s`` seconds.  A request at time ``e`` counts
  for the window ending at ``t`` while ``e > t - window_s``.

Each ``allow`` call returns a :class:`Decision` with the allow/deny verdict,
``retry_after_s`` (0.0 when allowed, otherwise the seconds until the request
would be admitted) and ``remaining`` (tokens or quota left after the call).

:func:`simulate_token_bucket` and :func:`simulate_sliding_window` replay a
whole trace of non-decreasing timestamps and return the per-request decisions
together with aggregate :class:`SimulationStats`.

Invalid parameters, non-numeric or non-finite values, empty-or-negative
rates/capacities/windows and out-of-order timestamps raise :class:`ValueError`.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "Decision",
    "SimulationStats",
    "SimulationResult",
    "TokenBucket",
    "SlidingWindowCounter",
    "simulate_token_bucket",
    "simulate_sliding_window",
]

# Tolerance absorbing float rounding when comparing refilled tokens to a cost.
_EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of one request at ``timestamp``."""

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationStats:
    """Aggregate counts for a replayed trace."""

    total: int
    allowed: int
    rejected: int
    rejection_rate: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions in trace order plus aggregate statistics."""

    decisions: tuple[Decision, ...]
    stats: SimulationStats


def _positive(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return number


def _timestamp(value: object, name: str = "timestamp") -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def _limit(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"limit must be an integer, got {value!r}")
    if value < 1:
        raise ValueError(f"limit must be at least 1, got {value!r}")
    return value


class TokenBucket:
    """Token bucket driven by explicit timestamps."""

    def __init__(self, rate_per_s: float, capacity: float, start: float = 0.0) -> None:
        self.rate_per_s = _positive(rate_per_s, "rate_per_s")
        self.capacity = _positive(capacity, "capacity")
        self._last = _timestamp(start, "start")
        self._tokens = self.capacity

    @property
    def tokens(self) -> float:
        """Tokens available at the time of the last call."""
        return self._tokens

    def allow(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Try to take ``cost`` tokens at ``timestamp``.

        Raises :class:`ValueError` when ``timestamp`` precedes the previous
        call (or ``start``), or when ``cost`` is not in ``(0, capacity]``.
        """
        now = _timestamp(timestamp)
        needed = _positive(cost, "cost")
        if needed > self.capacity:
            raise ValueError(f"cost {cost!r} exceeds capacity {self.capacity!r}")
        if now < self._last:
            raise ValueError(f"timestamp {now!r} is before previous time {self._last!r}")
        self._tokens = min(
            self.capacity, self._tokens + (now - self._last) * self.rate_per_s
        )
        self._last = now
        if self._tokens + _EPSILON >= needed:
            self._tokens = max(0.0, self._tokens - needed)
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (needed - self._tokens) / self.rate_per_s
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter: at most ``limit`` requests per ``window_s``."""

    def __init__(self, limit: int, window_s: float, start: float = 0.0) -> None:
        self.limit = _limit(limit)
        self.window_s = _positive(window_s, "window_s")
        self._last = _timestamp(start, "start")
        self._events: deque[float] = deque()

    @property
    def count(self) -> int:
        """Requests admitted within the window as of the last call."""
        return len(self._events)

    def allow(self, timestamp: float) -> Decision:
        """Admit or reject one request at ``timestamp``.

        Raises :class:`ValueError` when ``timestamp`` precedes the previous
        call (or ``start``).
        """
        now = _timestamp(timestamp)
        if now < self._last:
            raise ValueError(f"timestamp {now!r} is before previous time {self._last!r}")
        self._last = now
        cutoff = now - self.window_s
        while self._events and self._events[0] <= cutoff:
            self._events.popleft()
        if len(self._events) < self.limit:
            self._events.append(now)
            remaining = float(self.limit - len(self._events))
            return Decision(now, True, 0.0, remaining)
        retry_after = self._events[0] + self.window_s - now
        return Decision(now, False, retry_after, 0.0)


def _stats(decisions: list[Decision]) -> SimulationStats:
    total = len(decisions)
    allowed = sum(1 for d in decisions if d.allowed)
    rejected = total - allowed
    rate = rejected / total if total else 0.0
    return SimulationStats(total, allowed, rejected, rate)


def simulate_token_bucket(
    timestamps: Iterable[float],
    *,
    rate_per_s: float,
    capacity: float,
    start: float = 0.0,
) -> SimulationResult:
    """Replay a trace of request timestamps through a fresh token bucket."""
    bucket = TokenBucket(rate_per_s, capacity, start=start)
    decisions = [bucket.allow(ts) for ts in timestamps]
    return SimulationResult(tuple(decisions), _stats(decisions))


def simulate_sliding_window(
    timestamps: Iterable[float],
    *,
    limit: int,
    window_s: float,
    start: float = 0.0,
) -> SimulationResult:
    """Replay a trace of request timestamps through a fresh sliding window."""
    counter = SlidingWindowCounter(limit, window_s, start=start)
    decisions = [counter.allow(ts) for ts in timestamps]
    return SimulationResult(tuple(decisions), _stats(decisions))
