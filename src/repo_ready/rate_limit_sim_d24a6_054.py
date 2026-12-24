"""Deterministic rate-limit simulators for API quotas.

Two classic limiters are modelled, both driven purely by caller-supplied float
timestamps (seconds) so results never depend on the wall clock:

- :class:`TokenBucket`: holds up to ``capacity`` tokens, refilled continuously
  at ``rate_per_s``; each request spends one token. A full bucket absorbs a
  burst of ``capacity`` requests at once.
- :class:`SlidingWindowCounter`: counts requests in fixed windows of
  ``window_s`` seconds (aligned to multiples of ``window_s``) and estimates the
  rolling count as ``previous * (1 - elapsed / window_s) + current``; a request
  is allowed while that estimate plus one stays within ``limit``.

Every decision reports whether the request was allowed, how long to wait before
a retry would succeed (``retry_after_s``) and the capacity left afterwards.
:func:`simulate` replays a whole trace and adds aggregate rejection stats.

Invalid parameters and non-monotonic timestamps fail closed with
:class:`ValueError`. Only the Python standard library is used.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

__all__ = [
    "Decision",
    "Limiter",
    "SimulationResult",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate",
]

# Tolerance for float rounding, so retrying exactly at ``now + retry_after_s``
# succeeds instead of missing by a few ulps.
_EPS = 1e-9


def _check_positive(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{field} must be a finite positive number")
    return float(value)


def _check_timestamp(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    if not math.isfinite(value):
        raise ValueError("timestamp must be finite")
    return float(value)


@dataclass(frozen=True)
class Decision:
    """Outcome of one request at ``timestamp``."""

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions plus aggregate rejection stats for a trace."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float


class Limiter(Protocol):
    def request(self, now: float) -> Decision: ...


class _MonotonicClock:
    """Tracks the last seen timestamp and rejects any that go backwards."""

    def __init__(self) -> None:
        self._last: float | None = None

    def advance(self, now: object) -> float:
        timestamp = _check_timestamp(now)
        if self._last is not None and timestamp < self._last:
            raise ValueError(
                f"timestamp {timestamp} is earlier than previous {self._last}"
            )
        self._last = timestamp
        return timestamp


class TokenBucket:
    """Token bucket starting full, refilled at ``rate_per_s`` up to ``capacity``."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _check_positive(rate_per_s, "rate_per_s")
        self.capacity = _check_positive(capacity, "capacity")
        if self.capacity < 1:
            raise ValueError("capacity must be at least 1 so a request can succeed")
        self._tokens = self.capacity
        self._clock = _MonotonicClock()
        self._refilled_at: float | None = None

    def request(self, now: float) -> Decision:
        timestamp = self._clock.advance(now)
        if self._refilled_at is not None:
            elapsed = timestamp - self._refilled_at
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate_per_s)
        self._refilled_at = timestamp

        if self._tokens + _EPS >= 1:
            self._tokens = max(0.0, self._tokens - 1)
            return Decision(timestamp, True, 0.0, self._tokens)
        retry_after = (1 - self._tokens) / self.rate_per_s
        return Decision(timestamp, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter allowing about ``limit`` requests per ``window_s``."""

    def __init__(self, limit: int, window_s: float) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer")
        self.limit = limit
        self.window_s = _check_positive(window_s, "window_s")
        self._clock = _MonotonicClock()
        self._window_index: int | None = None
        self._current = 0
        self._previous = 0

    def _roll(self, timestamp: float) -> None:
        index = math.floor(timestamp / self.window_s)
        if self._window_index is None or index - self._window_index > 1:
            self._previous = 0
            self._current = 0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0
        self._window_index = index

    def _estimate(self, timestamp: float) -> float:
        assert self._window_index is not None
        elapsed = timestamp - self._window_index * self.window_s
        weight = max(0.0, 1 - elapsed / self.window_s)
        return self._previous * weight + self._current

    def _retry_after(self, timestamp: float) -> float:
        assert self._window_index is not None
        window_start = self._window_index * self.window_s
        headroom = self.limit - 1
        if self._current > headroom:
            # Wait for the next window, where today's count decays as "previous".
            next_start = window_start + self.window_s
            ready_at = next_start + self.window_s * (1 - headroom / self._current)
        else:
            # The current count fits; wait until the previous window decays enough.
            spare = headroom - self._current
            ready_at = window_start + self.window_s * (1 - spare / self._previous)
        return max(0.0, ready_at - timestamp)

    def request(self, now: float) -> Decision:
        timestamp = self._clock.advance(now)
        self._roll(timestamp)
        estimate = self._estimate(timestamp)
        if estimate + 1 <= self.limit + _EPS:
            self._current += 1
            remaining = max(0.0, self.limit - (estimate + 1))
            return Decision(timestamp, True, 0.0, remaining)
        remaining = max(0.0, self.limit - estimate)
        return Decision(timestamp, False, self._retry_after(timestamp), remaining)


def simulate(limiter: Limiter, timestamps: Iterable[float]) -> SimulationResult:
    """Replay a request trace through ``limiter`` and summarise the outcome.

    The whole trace is validated before any request is applied, so a
    non-monotonic or non-numeric trace raises ``ValueError`` without mutating
    the limiter.
    """
    trace = [_check_timestamp(value) for value in timestamps]
    for earlier, later in zip(trace, trace[1:]):
        if later < earlier:
            raise ValueError(f"trace is not monotonic: {later} follows {earlier}")

    decisions = tuple(limiter.request(timestamp) for timestamp in trace)
    allowed = sum(1 for decision in decisions if decision.allowed)
    rejected = len(decisions) - allowed
    rate = rejected / len(decisions) if decisions else 0.0
    return SimulationResult(decisions, len(decisions), allowed, rejected, rate)
