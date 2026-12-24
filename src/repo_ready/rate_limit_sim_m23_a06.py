"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven purely by caller-supplied float
timestamps (seconds); nothing reads the wall clock, so replaying the same
trace always yields the same decisions.

:class:`TokenBucket`
    Holds up to ``capacity`` tokens and refills continuously at
    ``rate_per_s``.  Each request consumes one token.  A full bucket absorbs a
    burst of ``floor(capacity)`` requests at a single instant.

:class:`SlidingWindowCounter`
    Counts requests in fixed windows of ``window_s`` seconds aligned to
    ``t = 0`` and estimates the sliding-window load as::

        estimate = previous_count * (1 - elapsed / window_s) + current_count

    A request is allowed while ``estimate + 1 <= limit``.

Every decision reports ``retry_after_s``: zero when allowed, otherwise the
exact delay after which the same request would be allowed if no other
requests arrive.  :func:`simulate` replays a trace through a limiter and
returns per-request decisions plus aggregate rejection statistics.

Invalid parameters and timestamps that are non-finite or move backwards are
rejected with :class:`ValueError` before any state changes.  Only the Python
standard library is used.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Protocol

__all__ = [
    "Decision",
    "SimulationResult",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate",
]

# Tolerance absorbing float error when refill lands exactly on a whole token.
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
    """Per-request decisions and aggregate statistics for one trace."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float


class Limiter(Protocol):
    def request(self, timestamp: float) -> Decision: ...


def _positive(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {type(value).__name__}")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return float(value)


def _timestamp(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"timestamp must be a number, got {type(value).__name__}")
    if not math.isfinite(value):
        raise ValueError(f"timestamp must be finite, got {value!r}")
    return float(value)


class _Clock:
    """Tracks the last seen timestamp and rejects time moving backwards."""

    def __init__(self) -> None:
        self._last: float | None = None

    def advance(self, timestamp: float) -> float:
        t = _timestamp(timestamp)
        if self._last is not None and t < self._last:
            raise ValueError(f"timestamp {t!r} is earlier than previous timestamp {self._last!r}")
        self._last = t
        return t


class TokenBucket:
    """Token-bucket limiter refilling ``rate_per_s`` tokens per second."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _positive("rate_per_s", rate_per_s)
        self.capacity = _positive("capacity", capacity)
        if self.capacity < 1:
            raise ValueError(f"capacity must be at least 1 token, got {capacity!r}")
        self._tokens = self.capacity
        self._refilled_at: float | None = None
        self._clock = _Clock()

    def request(self, timestamp: float) -> Decision:
        t = self._clock.advance(timestamp)
        if self._refilled_at is not None:
            refill = (t - self._refilled_at) * self.rate_per_s
            self._tokens = min(self.capacity, self._tokens + refill)
        self._refilled_at = t

        if self._tokens + _EPSILON >= 1:
            self._tokens = max(0.0, self._tokens - 1)
            return Decision(t, True, 0.0, self._tokens)
        retry_after = (1 - self._tokens) / self.rate_per_s
        return Decision(t, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window-counter limiter allowing ``limit`` requests per ``window_s``."""

    def __init__(self, limit: int, window_s: float) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError(f"limit must be an int, got {type(limit).__name__}")
        if limit <= 0:
            raise ValueError(f"limit must be positive, got {limit!r}")
        self.limit = limit
        self.window_s = _positive("window_s", window_s)
        self._window_index: int | None = None
        self._current = 0
        self._previous = 0
        self._clock = _Clock()

    def request(self, timestamp: float) -> Decision:
        t = self._clock.advance(timestamp)
        index = math.floor(t / self.window_s)
        if self._window_index is None or index - self._window_index > 1:
            self._previous = 0
            self._current = 0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0
        self._window_index = index

        elapsed = t - index * self.window_s
        estimate = self._previous * (1 - elapsed / self.window_s) + self._current
        if estimate + 1 <= self.limit + _EPSILON:
            self._current += 1
            return Decision(t, True, 0.0, max(0.0, self.limit - estimate - 1))
        retry_after = self._retry_after(elapsed)
        return Decision(t, False, retry_after, max(0.0, self.limit - estimate))

    def _retry_after(self, elapsed: float) -> float:
        """Delay until ``estimate + 1 <= limit`` assuming no further requests."""
        headroom = self.limit - 1 - self._current
        if headroom >= 0:
            # Denied with headroom implies previous > 0; its weight decays
            # linearly and reaches the threshold within this window.
            target = self.window_s * (1 - headroom / self._previous)
            return max(0.0, target - elapsed)
        # current >= limit: wait into the next window, where the current
        # count becomes "previous" and decays from there.
        until_next = self.window_s - elapsed
        decay = self.window_s * (1 - (self.limit - 1) / self._current)
        return until_next + decay


def simulate(limiter: Limiter, timestamps: Iterable[float]) -> SimulationResult:
    """Replay ``timestamps`` through ``limiter`` and summarise the decisions.

    The whole trace is validated (finite and non-decreasing) before any
    request reaches the limiter, so an invalid trace leaves it untouched.
    """
    trace = [_timestamp(value) for value in timestamps]
    for earlier, later in zip(trace, trace[1:]):
        if later < earlier:
            raise ValueError(f"trace is not monotonic: {later!r} follows {earlier!r}")

    decisions = tuple(limiter.request(t) for t in trace)
    allowed = sum(1 for d in decisions if d.allowed)
    rejected = len(decisions) - allowed
    rate = rejected / len(decisions) if decisions else 0.0
    return SimulationResult(decisions, len(decisions), allowed, rejected, rate)
