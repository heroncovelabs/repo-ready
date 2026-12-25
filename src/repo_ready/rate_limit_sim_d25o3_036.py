"""Deterministic token-bucket and sliding-window-counter rate-limit simulators.

Pure standard library.  Nothing here reads the wall clock: every decision is
driven by explicit float timestamps supplied by the caller, so the same trace
always produces the same output.

- :class:`TokenBucket` holds up to ``capacity`` tokens and refills continuously
  at ``rate`` tokens per second.  A request costs one token.  A burst of up to
  ``capacity`` requests is absorbed at once; afterwards requests are paced by
  the refill rate.
- :class:`SlidingWindowCounter` allows at most ``limit`` requests in any window
  of ``window_s`` seconds, counting the requests that fall in the window
  ``(now - window_s, now]``.

Both limiters take non-decreasing timestamps.  A timestamp earlier than the
previous one raises :class:`ValueError` (fail-closed).  Each call to
``allow`` returns a :class:`Decision`; :func:`simulate` runs a whole trace and
returns a :class:`SimulationResult` with aggregate rejection statistics.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, field

__all__ = [
    "Decision",
    "SimulationResult",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate",
]


def _positive_finite(value: object, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a positive number, got {value!r}")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{field_name} must be a positive finite number, got {value!r}")
    return number


def _timestamp(value: object, field_name: str = "timestamp") -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a finite number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{field_name} must be a finite number, got {value!r}")
    return number


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``retry_after_s`` is 0.0 for allowed requests, otherwise the earliest time
    in seconds after ``timestamp`` at which a retry would be allowed.
    ``remaining`` is the whole number of requests (token bucket: whole tokens;
    sliding window: free slots) still available after this decision.
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: int


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions plus aggregate statistics for one trace."""

    decisions: tuple[Decision, ...] = field(default_factory=tuple)
    total: int = 0
    allowed: int = 0
    rejected: int = 0

    @property
    def rejection_rate(self) -> float:
        """Fraction of requests rejected; 0.0 for an empty trace."""
        return self.rejected / self.total if self.total else 0.0


class TokenBucket:
    """Continuous-refill token bucket driven by explicit timestamps."""

    def __init__(self, rate: float, capacity: float) -> None:
        self.rate = _positive_finite(rate, "rate")
        self.capacity = _positive_finite(capacity, "capacity")
        self._tokens = self.capacity
        self._last: float | None = None

    def _refill(self, now: float) -> None:
        if self._last is None:
            self._last = now
            return
        if now < self._last:
            raise ValueError(
                f"timestamp {now!r} is earlier than previous timestamp {self._last!r}"
            )
        elapsed = now - self._last
        self._tokens = min(self.capacity, self._tokens + elapsed * self.rate)
        self._last = now

    def allow(self, timestamp: float) -> Decision:
        """Consume one token at ``timestamp`` if available."""
        now = _timestamp(timestamp)
        self._refill(now)
        if self._tokens >= 1.0:
            self._tokens -= 1.0
            return Decision(now, True, 0.0, int(math.floor(self._tokens + 1e-9)))
        retry_after = (1.0 - self._tokens) / self.rate
        return Decision(now, False, retry_after, int(math.floor(self._tokens + 1e-9)))


class SlidingWindowCounter:
    """Allow at most ``limit`` requests in any trailing ``window_s`` seconds."""

    def __init__(self, limit: int, window_s: float) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError(f"limit must be a positive integer, got {limit!r}")
        if limit <= 0:
            raise ValueError(f"limit must be a positive integer, got {limit!r}")
        self.limit = limit
        self.window_s = _positive_finite(window_s, "window_s")
        self._events: deque[float] = deque()
        self._last: float | None = None

    def allow(self, timestamp: float) -> Decision:
        """Record a request at ``timestamp`` if the window has room."""
        now = _timestamp(timestamp)
        if self._last is not None and now < self._last:
            raise ValueError(
                f"timestamp {now!r} is earlier than previous timestamp {self._last!r}"
            )
        self._last = now
        cutoff = now - self.window_s
        while self._events and self._events[0] <= cutoff:
            self._events.popleft()
        if len(self._events) < self.limit:
            self._events.append(now)
            return Decision(now, True, 0.0, self.limit - len(self._events))
        # The oldest counted request leaves the window at events[0] + window_s.
        retry_after = self._events[0] + self.window_s - now
        return Decision(now, False, retry_after, 0)


def simulate(limiter: TokenBucket | SlidingWindowCounter, timestamps: Iterable[float]) -> SimulationResult:
    """Run ``limiter`` over a trace of non-decreasing ``timestamps``.

    Raises :class:`ValueError` for a non-numeric or non-finite timestamp, or
    for a timestamp earlier than the one before it.
    """
    decisions = tuple(limiter.allow(t) for t in timestamps)
    allowed = sum(1 for d in decisions if d.allowed)
    total = len(decisions)
    return SimulationResult(
        decisions=decisions,
        total=total,
        allowed=allowed,
        rejected=total - allowed,
    )
