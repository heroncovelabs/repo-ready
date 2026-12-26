"""Deterministic token-bucket and sliding-window-counter rate-limit simulators.

Both limiters are driven entirely by explicit float timestamps supplied by the
caller; no wall-clock time is read, so every run is reproducible.

``TokenBucket(rate, capacity)`` starts full, refills ``rate`` tokens per second
up to ``capacity`` and spends ``cost`` tokens per allowed request.

``SlidingWindowCounter(limit, window_s)`` allows at most ``limit`` allowed
requests in any half-open window ``(t - window_s, t]``.  Denied requests are
not recorded.

``simulate_trace`` replays a monotonic trace of timestamps through a limiter
and returns per-request decisions plus aggregate rejection statistics.

Invalid parameters, non-finite or non-numeric timestamps and non-monotonic
timestamps raise ``ValueError``; no input values are echoed into messages.
"""

from __future__ import annotations

import math
import numbers
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Union

_TOKEN_EPSILON = 1e-12


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``retry_after_s`` is ``0.0`` for allowed requests and the number of seconds
    until the request would be allowed for denied requests.  ``remaining`` is
    the tokens (token bucket) or free slots (window counter) left after the
    decision.
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationStats:
    """Aggregate counts for a simulated trace."""

    total: int
    allowed: int
    denied: int
    rejection_rate: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions and aggregate statistics for a trace."""

    decisions: tuple[Decision, ...]
    stats: SimulationStats


def _positive(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a finite positive number")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be a finite positive number")
    return number


def _timestamp(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError("timestamp must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("timestamp must be a finite number")
    return number


def _check_monotonic(previous: Union[float, None], now: float) -> None:
    if previous is not None and now < previous:
        raise ValueError("timestamps must be monotonic non-decreasing")


class TokenBucket:
    """Token bucket that starts full and refills continuously at ``rate``."""

    def __init__(self, rate: float, capacity: float) -> None:
        self._rate = _positive("rate", rate)
        self._capacity = _positive("capacity", capacity)
        self._tokens = self._capacity
        self._last: Union[float, None] = None

    @property
    def rate(self) -> float:
        return self._rate

    @property
    def capacity(self) -> float:
        return self._capacity

    @property
    def last_timestamp(self) -> Union[float, None]:
        return self._last

    def try_acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Attempt to spend ``cost`` tokens at ``timestamp``."""
        now = _timestamp(timestamp)
        needed = _positive("cost", cost)
        if needed > self._capacity:
            raise ValueError("cost must not exceed capacity")
        _check_monotonic(self._last, now)

        if self._last is not None:
            elapsed = now - self._last
            self._tokens = min(self._capacity, self._tokens + elapsed * self._rate)
        self._last = now

        if self._tokens + _TOKEN_EPSILON >= needed:
            self._tokens = max(0.0, self._tokens - needed)
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (needed - self._tokens) / self._rate
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Allow at most ``limit`` requests in any window of ``window_s`` seconds."""

    def __init__(self, limit: int, window_s: float) -> None:
        if isinstance(limit, bool) or not isinstance(limit, numbers.Integral) or limit <= 0:
            raise ValueError("limit must be a positive integer")
        self._limit = int(limit)
        self._window = _positive("window_s", window_s)
        self._events: deque[float] = deque()
        self._last: Union[float, None] = None

    @property
    def limit(self) -> int:
        return self._limit

    @property
    def window_s(self) -> float:
        return self._window

    @property
    def last_timestamp(self) -> Union[float, None]:
        return self._last

    def try_acquire(self, timestamp: float) -> Decision:
        """Attempt to record one request at ``timestamp``."""
        now = _timestamp(timestamp)
        _check_monotonic(self._last, now)
        self._last = now

        while self._events and now - self._events[0] >= self._window:
            self._events.popleft()

        if len(self._events) < self._limit:
            self._events.append(now)
            remaining = float(self._limit - len(self._events))
            return Decision(now, True, 0.0, remaining)
        retry_after = self._events[0] + self._window - now
        return Decision(now, False, retry_after, 0.0)


def simulate_trace(
    limiter: Union[TokenBucket, SlidingWindowCounter],
    timestamps: Iterable[float],
) -> SimulationResult:
    """Replay a monotonic trace of request timestamps through ``limiter``.

    The whole trace is validated before the limiter is touched, so an invalid
    trace leaves the limiter state unchanged.
    """
    times = [_timestamp(value) for value in timestamps]
    previous = limiter.last_timestamp
    for now in times:
        _check_monotonic(previous, now)
        previous = now

    decisions = tuple(limiter.try_acquire(now) for now in times)
    total = len(decisions)
    allowed = sum(1 for decision in decisions if decision.allowed)
    denied = total - allowed
    rejection_rate = denied / total if total else 0.0
    stats = SimulationStats(
        total=total,
        allowed=allowed,
        denied=denied,
        rejection_rate=rejection_rate,
    )
    return SimulationResult(decisions=decisions, stats=stats)
