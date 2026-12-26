"""Deterministic rate-limit simulators for API quotas.

Two classic limiters are modelled, both driven purely by caller-supplied
float timestamps (seconds) so results are reproducible and never depend on
the wall clock:

* :class:`TokenBucket` holds up to ``capacity`` tokens and refills
  continuously at ``rate_per_s``; each request spends one token.
* :class:`SlidingWindowCounter` approximates a sliding window by weighting
  the previous fixed window's count by how much of it still overlaps the
  sliding window, plus the current window's count.

:func:`simulate` replays a trace of request timestamps through a limiter and
returns per-request decisions together with aggregate rejection statistics.
Invalid parameters and non-monotonic or non-finite timestamps fail closed
with ``ValueError``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

# Tolerance for float comparisons so exact refills (e.g. 0.1 s at 10/s) count.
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
    """Per-request decisions and aggregate rejection statistics for a trace."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    longest_rejection_streak: int


class Limiter(Protocol):
    def request(self, timestamp: float) -> Decision: ...


def _positive_number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return float(value)


def _timestamp(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    if not math.isfinite(value):
        raise ValueError("timestamp must be finite")
    return float(value)


class _MonotonicClock:
    """Tracks the last seen timestamp and rejects time going backwards."""

    def __init__(self) -> None:
        self.last: float | None = None

    def advance(self, timestamp: object) -> float:
        now = _timestamp(timestamp)
        if self.last is not None and now < self.last:
            raise ValueError("timestamps must be non-decreasing")
        self.last = now
        return now


class TokenBucket:
    """Token bucket that starts full and refills at ``rate_per_s`` tokens/s."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _positive_number("rate_per_s", rate_per_s)
        self.capacity = _positive_number("capacity", capacity)
        if self.capacity < 1:
            raise ValueError("capacity must be at least 1 token")
        self._tokens = self.capacity
        self._clock = _MonotonicClock()

    def request(self, timestamp: float) -> Decision:
        previous = self._clock.last
        now = self._clock.advance(timestamp)
        if previous is not None:
            refill = (now - previous) * self.rate_per_s
            self._tokens = min(self.capacity, self._tokens + refill)

        if self._tokens >= 1 - _EPS:
            self._tokens = max(0.0, self._tokens - 1)
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (1 - self._tokens) / self.rate_per_s
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window-counter limiter allowing ``limit`` requests per window."""

    def __init__(self, limit: int, window_s: float) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer")
        self.limit = limit
        self.window_s = _positive_number("window_s", window_s)
        self._window_index: int | None = None
        self._previous_count = 0
        self._current_count = 0
        self._clock = _MonotonicClock()

    def request(self, timestamp: float) -> Decision:
        now = self._clock.advance(timestamp)
        self._roll_to(math.floor(now / self.window_s))
        window_start = self._window_index * self.window_s
        elapsed_fraction = (now - window_start) / self.window_s
        weighted = self._previous_count * (1 - elapsed_fraction) + self._current_count

        if weighted + 1 <= self.limit + _EPS:
            self._current_count += 1
            remaining = max(0.0, self.limit - weighted - 1)
            return Decision(now, True, 0.0, remaining)
        remaining = max(0.0, self.limit - weighted)
        return Decision(now, False, self._retry_after(now, window_start), remaining)

    def _roll_to(self, index: int) -> None:
        if self._window_index == index:
            return
        if self._window_index is not None and index == self._window_index + 1:
            self._previous_count = self._current_count
        else:
            self._previous_count = 0
        self._current_count = 0
        self._window_index = index

    def _retry_after(self, now: float, window_start: float) -> float:
        """Seconds until the weighted count leaves room for one more request."""
        headroom = self.limit - self._current_count - 1
        if headroom >= 0:
            # The previous window's weight decays linearly within this window.
            fraction = 1 - headroom / self._previous_count
            ready_at = window_start + fraction * self.window_s
        else:
            # Only the next window can help; the current count then decays.
            fraction = max(0.0, 1 - (self.limit - 1) / self._current_count)
            ready_at = window_start + (1 + fraction) * self.window_s
        return max(0.0, ready_at - now)


def simulate(limiter: Limiter, timestamps: Sequence[float]) -> SimulationResult:
    """Replay ``timestamps`` through ``limiter`` and summarise the decisions.

    The whole trace is validated before any request is applied, so an invalid
    trace raises ``ValueError`` without mutating the limiter.
    """
    previous: float | None = None
    for value in timestamps:
        now = _timestamp(value)
        if previous is not None and now < previous:
            raise ValueError("trace timestamps must be non-decreasing")
        previous = now

    decisions = tuple(limiter.request(value) for value in timestamps)
    allowed = sum(1 for decision in decisions if decision.allowed)
    rejected = len(decisions) - allowed
    streak = longest = 0
    for decision in decisions:
        streak = 0 if decision.allowed else streak + 1
        longest = max(longest, streak)
    return SimulationResult(
        decisions=decisions,
        total=len(decisions),
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / len(decisions) if decisions else 0.0,
        longest_rejection_streak=longest,
    )
