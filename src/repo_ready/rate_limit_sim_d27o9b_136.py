"""Deterministic token-bucket and sliding-window-counter rate-limit simulators.

Both limiters are driven entirely by explicit float timestamps (seconds); no
wall clock is ever consulted, so a trace always yields the same decisions.
Every request costs one unit and denied requests consume nothing.

:class:`TokenBucket`
    Starts full with ``capacity`` tokens and refills continuously at
    ``refill_rate_per_s`` up to ``capacity``.  A request is allowed when at
    least one token is available; otherwise ``retry_after_s`` is the time until
    one whole token has refilled.

:class:`SlidingWindowCounter`
    Approximates a rolling window of ``window_s`` seconds by weighting the
    previous fixed window's count by the fraction of it still overlapping the
    rolling window::

        estimate = previous * (window_s - elapsed) / window_s + current

    A request is allowed when ``estimate + 1 <= limit``; otherwise
    ``retry_after_s`` is the earliest delay at which that would hold.

:func:`simulate` replays a whole trace and returns per-request decisions plus
aggregate rejection stats.  Invalid parameters, non-finite or negative
timestamps and decreasing traces fail closed with :class:`ValueError`.
Only the Python standard library is used.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Optional, Union

__all__ = [
    "Decision",
    "SimulationResult",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate",
]

# Absorbs float rounding so a retry at ``t + retry_after_s`` is admitted.
_EPS = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request."""

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions and aggregate rejection stats for a trace."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float


def _positive(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return number


def _timestamp(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"timestamp must be a number, got {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"timestamp must be a finite non-negative number, got {value!r}")
    return number


class _Limiter:
    def __init__(self) -> None:
        self._last: Optional[float] = None

    @property
    def last_timestamp(self) -> Optional[float]:
        return self._last

    def _advance(self, timestamp: object) -> float:
        now = _timestamp(timestamp)
        if self._last is not None and now < self._last:
            raise ValueError(f"timestamp {now} precedes previous timestamp {self._last}")
        self._last = now
        return now


class TokenBucket(_Limiter):
    """Token bucket holding up to ``capacity`` tokens, refilled continuously."""

    def __init__(self, capacity: float, refill_rate_per_s: float) -> None:
        super().__init__()
        self.capacity = _positive("capacity", capacity)
        if self.capacity < 1:
            raise ValueError(f"capacity must be at least 1 token, got {capacity!r}")
        self.refill_rate_per_s = _positive("refill_rate_per_s", refill_rate_per_s)
        self._tokens = self.capacity

    def acquire(self, timestamp: float) -> Decision:
        previous = self._last
        now = self._advance(timestamp)
        if previous is not None:
            refilled = self._tokens + (now - previous) * self.refill_rate_per_s
            self._tokens = min(self.capacity, refilled)
        if self._tokens + _EPS >= 1:
            self._tokens = max(0.0, self._tokens - 1)
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (1 - self._tokens) / self.refill_rate_per_s
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter(_Limiter):
    """Sliding-window counter allowing ``limit`` requests per ``window_s``."""

    def __init__(self, limit: int, window_s: float) -> None:
        super().__init__()
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError(f"limit must be a positive integer, got {limit!r}")
        self.limit = limit
        self.window_s = _positive("window_s", window_s)
        self._window_index: Optional[int] = None
        self._previous = 0
        self._current = 0

    def _roll(self, now: float) -> int:
        index = math.floor(now / self.window_s)
        if self._window_index is None or index > self._window_index + 1:
            self._previous = 0
            self._current = 0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0
        self._window_index = index
        return index

    def _estimate(self, elapsed: float) -> float:
        weight = (self.window_s - elapsed) / self.window_s
        return self._previous * weight + self._current

    def acquire(self, timestamp: float) -> Decision:
        now = self._advance(timestamp)
        window_start = self._roll(now) * self.window_s
        elapsed = now - window_start
        estimate = self._estimate(elapsed)
        if estimate + 1 <= self.limit + _EPS:
            self._current += 1
            return Decision(now, True, 0.0, max(0.0, self.limit - estimate - 1))
        return Decision(now, False, self._retry_after(now, window_start), max(0.0, self.limit - estimate))

    def _retry_after(self, now: float, window_start: float) -> float:
        budget = self.limit - 1
        if self._current <= budget:
            # Wait inside this window until the previous window's weight decays.
            needed = self.window_s * (1 - (budget - self._current) / self._previous)
            return max(0.0, window_start + needed - now)
        # The current window is full: wait until it becomes the decaying one.
        needed = self.window_s * (1 - budget / self._current)
        return window_start + self.window_s + needed - now


Limiter = Union[TokenBucket, SlidingWindowCounter]


def simulate(limiter: Limiter, timestamps: Iterable[float]) -> SimulationResult:
    """Replay ``timestamps`` through ``limiter``, validating the trace first."""
    trace = [_timestamp(value) for value in timestamps]
    previous = limiter.last_timestamp
    for now in trace:
        if previous is not None and now < previous:
            raise ValueError(f"trace is not monotonic: {now} follows {previous}")
        previous = now
    decisions = tuple(limiter.acquire(now) for now in trace)
    allowed = sum(1 for decision in decisions if decision.allowed)
    total = len(decisions)
    rejected = total - allowed
    return SimulationResult(
        decisions=decisions,
        total=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / total if total else 0.0,
    )
