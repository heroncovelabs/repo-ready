"""Deterministic rate-limit simulators for API quotas.

Both limiters are driven purely by caller-supplied float timestamps (seconds);
nothing here reads the wall clock, so identical traces always produce identical
decisions. Every request costs exactly one unit of quota.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Protocol, Tuple

# Absorbs float drift such as 0.1 * 10 != 1.0 when comparing quota amounts.
_EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationReport:
    decisions: Tuple[Decision, ...]
    total: int
    allowed: int
    denied: int
    rejection_rate: float
    max_retry_after_s: float


class Limiter(Protocol):
    def acquire(self, timestamp: float) -> Decision: ...


def _positive_number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return number


def _timestamp(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("timestamp must be finite")
    return number


class TokenBucket:
    """Bucket starting full at ``capacity`` and refilling ``rate_per_s`` tokens per second."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _positive_number("rate_per_s", rate_per_s)
        self.capacity = _positive_number("capacity", capacity)
        if self.capacity < 1:
            raise ValueError("capacity must be at least 1 so a request can ever be allowed")
        self._tokens = self.capacity
        self._last: float | None = None

    def acquire(self, timestamp: float) -> Decision:
        now = _timestamp(timestamp)
        if self._last is not None:
            if now < self._last:
                raise ValueError("timestamps must be non-decreasing")
            self._tokens = min(self.capacity, self._tokens + (now - self._last) * self.rate_per_s)
        self._last = now

        if self._tokens + _EPSILON >= 1:
            self._tokens = max(0.0, self._tokens - 1)
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (1 - self._tokens) / self.rate_per_s
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window-counter limiter allowing ``limit`` requests per ``window_s``.

    Windows are aligned to multiples of ``window_s``. The current load is
    estimated as the previous window's count weighted by its remaining overlap
    with the sliding window, plus the current window's count.
    """

    def __init__(self, limit: int, window_s: float) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("limit must be a positive integer")
        self.limit = limit
        self.window_s = _positive_number("window_s", window_s)
        self._window_index: int | None = None
        self._current = 0
        self._previous = 0
        self._last: float | None = None

    def acquire(self, timestamp: float) -> Decision:
        now = _timestamp(timestamp)
        if self._last is not None and now < self._last:
            raise ValueError("timestamps must be non-decreasing")
        self._last = now
        self._advance(now)

        window_start = self._window_index * self.window_s
        elapsed = now - window_start
        estimate = self._previous * (1 - elapsed / self.window_s) + self._current

        if estimate + 1 <= self.limit + _EPSILON:
            self._current += 1
            return Decision(now, True, 0.0, max(0.0, self.limit - estimate - 1))
        retry_after = self._retry_after(elapsed)
        return Decision(now, False, retry_after, max(0.0, self.limit - estimate))

    def _advance(self, now: float) -> None:
        index = math.floor(now / self.window_s)
        if self._window_index is None or index - self._window_index > 1:
            self._previous = 0
            self._current = 0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0
        self._window_index = index

    def _retry_after(self, elapsed: float) -> float:
        headroom = self.limit - self._current - 1
        if headroom >= 0:
            # Still within the current window: wait for the previous window's weight to decay.
            needed = self.window_s * (1 - headroom / self._previous)
            return max(0.0, needed - elapsed)
        # Must wait for the next window, where the current count becomes the decaying weight.
        until_next = self.window_s - elapsed
        needed = self.window_s * (1 - (self.limit - 1) / self._current)
        return until_next + max(0.0, needed)


def simulate(limiter: Limiter, timestamps: Iterable[float]) -> SimulationReport:
    """Feed a request trace to ``limiter`` and summarise its decisions.

    The whole trace is validated before any request is applied, so an invalid
    trace leaves the limiter untouched.
    """
    trace = [_timestamp(value) for value in timestamps]
    for earlier, later in zip(trace, trace[1:]):
        if later < earlier:
            raise ValueError("trace timestamps must be non-decreasing")

    decisions = tuple(limiter.acquire(now) for now in trace)
    allowed = sum(1 for decision in decisions if decision.allowed)
    denied = len(decisions) - allowed
    return SimulationReport(
        decisions=decisions,
        total=len(decisions),
        allowed=allowed,
        denied=denied,
        rejection_rate=denied / len(decisions) if decisions else 0.0,
        max_retry_after_s=max((decision.retry_after_s for decision in decisions), default=0.0),
    )
