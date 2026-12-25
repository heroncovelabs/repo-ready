"""Deterministic rate-limit simulators for API quotas.

Pure standard library.  Two limiters are driven entirely by explicit float
timestamps (seconds), never by the wall clock:

- :class:`TokenBucket`: holds up to ``capacity`` tokens, starts full and
  refills continuously at ``rate_per_s`` tokens per second.  Each request
  consumes one token; bursts up to ``capacity`` are absorbed at once.
- :class:`SlidingWindowCounter`: admits at most ``limit`` requests within any
  window ``(t - window_s, t]``.  Denied requests are not recorded.

Each ``try_acquire(timestamp)`` returns a :class:`Decision` carrying the
allow/deny outcome, ``retry_after_s`` (0.0 when allowed, otherwise the seconds
until a request would be admitted) and ``remaining`` (tokens or free slots
left after the decision).

:func:`simulate_token_bucket` and :func:`simulate_sliding_window` replay a
whole trace and return a :class:`SimulationResult` with the per-request
decisions and aggregate :class:`SimulationStats`.

Invalid parameters and malformed or non-monotonic traces raise
:class:`ValueError` (fail-closed).
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "Decision",
    "SimulationResult",
    "SimulationStats",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate_sliding_window",
    "simulate_token_bucket",
]

# Tolerance absorbing float error in token refill arithmetic.
_EPS = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of one request at ``timestamp``."""

    timestamp: float
    allowed: bool
    remaining: float
    retry_after_s: float


@dataclass(frozen=True)
class SimulationStats:
    """Aggregate counts for a replayed trace."""

    total: int
    allowed: int
    rejected: int
    rejection_rate: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions (in trace order) and aggregate statistics."""

    decisions: tuple[Decision, ...]
    stats: SimulationStats


def _number(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a finite number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{field} must be a finite number, got {value!r}")
    return number


def _positive(value: object, field: str) -> float:
    number = _number(value, field)
    if number <= 0:
        raise ValueError(f"{field} must be positive, got {value!r}")
    return number


def _limit(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"limit must be an integer, got {value!r}")
    if value < 1:
        raise ValueError(f"limit must be at least 1, got {value!r}")
    return value


def _timestamp(value: object, previous: float | None) -> float:
    timestamp = _number(value, "timestamp")
    if previous is not None and timestamp < previous:
        raise ValueError(
            f"timestamps must be non-decreasing: {timestamp!r} follows {previous!r}"
        )
    return timestamp


class TokenBucket:
    """Token bucket with explicit timestamps; starts full at the first request."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _positive(rate_per_s, "rate_per_s")
        self.capacity = _positive(capacity, "capacity")
        if self.capacity < 1:
            raise ValueError(f"capacity must hold at least 1 token, got {capacity!r}")
        self._tokens = self.capacity
        self._last: float | None = None

    def try_acquire(self, timestamp: float) -> Decision:
        """Consume one token at ``timestamp`` if available."""
        now = _timestamp(timestamp, self._last)
        if self._last is not None:
            refilled = self._tokens + (now - self._last) * self.rate_per_s
            self._tokens = min(self.capacity, refilled)
        self._last = now
        if self._tokens + _EPS >= 1.0:
            self._tokens = max(0.0, self._tokens - 1.0)
            return Decision(now, True, self._tokens, 0.0)
        retry_after = (1.0 - self._tokens) / self.rate_per_s
        return Decision(now, False, self._tokens, retry_after)


class SlidingWindowCounter:
    """Sliding-window counter admitting at most ``limit`` requests per window."""

    def __init__(self, limit: int, window_s: float) -> None:
        self.limit = _limit(limit)
        self.window_s = _positive(window_s, "window_s")
        self._events: deque[float] = deque()
        self._last: float | None = None

    def try_acquire(self, timestamp: float) -> Decision:
        """Admit a request at ``timestamp`` if fewer than ``limit`` fall in its window."""
        now = _timestamp(timestamp, self._last)
        self._last = now
        cutoff = now - self.window_s
        while self._events and self._events[0] <= cutoff:
            self._events.popleft()
        if len(self._events) < self.limit:
            self._events.append(now)
            return Decision(now, True, float(self.limit - len(self._events)), 0.0)
        retry_after = self._events[0] + self.window_s - now
        return Decision(now, False, float(self.limit - len(self._events)), retry_after)


def _replay(limiter: TokenBucket | SlidingWindowCounter, timestamps: Iterable[float]) -> SimulationResult:
    decisions = tuple(limiter.try_acquire(t) for t in timestamps)
    total = len(decisions)
    allowed = sum(1 for d in decisions if d.allowed)
    rejected = total - allowed
    stats = SimulationStats(
        total=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / total if total else 0.0,
    )
    return SimulationResult(decisions=decisions, stats=stats)


def simulate_token_bucket(
    timestamps: Iterable[float], *, rate_per_s: float, capacity: float
) -> SimulationResult:
    """Replay a request trace (seconds, non-decreasing) through a token bucket."""
    return _replay(TokenBucket(rate_per_s, capacity), timestamps)


def simulate_sliding_window(
    timestamps: Iterable[float], *, limit: int, window_s: float
) -> SimulationResult:
    """Replay a request trace (seconds, non-decreasing) through a sliding window."""
    return _replay(SlidingWindowCounter(limit, window_s), timestamps)
