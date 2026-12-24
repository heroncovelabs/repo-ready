"""Deterministic rate-limit simulators for API quotas.

Two classic limiters are modelled, both driven purely by caller-supplied float
timestamps (seconds) so a simulation never consults the wall clock and always
produces the same result for the same trace:

* :class:`TokenBucket` holds up to ``capacity`` tokens, refilled continuously
  at ``rate_per_s``.  Each request spends one token, so bursts up to the
  capacity are absorbed and the long-run rate is bounded by the refill rate.
* :class:`SlidingWindowCounter` approximates a sliding window by weighting the
  previous fixed window's count by how much of it still overlaps the sliding
  window, plus the current window's count.

:func:`simulate` replays a trace of request timestamps against a limiter and
returns per-request decisions together with aggregate rejection statistics.

Invalid parameters and non-monotonic or non-finite timestamps fail closed
with ``ValueError`` before any limiter state is changed.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

# Tolerance absorbing float rounding in refill arithmetic, so a bucket that is
# mathematically full enough (e.g. 3 * (1/3) tokens) still admits a request.
_EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request.

    ``retry_after_s`` is ``0.0`` for allowed requests; for denied requests it
    is the shortest wait after which the same request would be allowed,
    assuming no other traffic.  ``remaining`` is the quota left after the
    decision (tokens for a bucket, request slots for a window counter).
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions plus aggregate rejection statistics."""

    decisions: tuple[Decision, ...]
    total_requests: int
    allowed_count: int
    rejected_count: int
    rejection_rate: float
    max_retry_after_s: float


class Limiter(Protocol):
    def allow(self, timestamp: float) -> Decision: ...


class TokenBucket:
    """Token-bucket limiter that starts full at the first request."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _positive("rate_per_s", rate_per_s)
        self.capacity = _positive("capacity", capacity)
        if self.capacity < 1:
            raise ValueError("capacity must be at least 1 so a request can ever be allowed")
        self._tokens = self.capacity
        self._last: float | None = None

    def allow(self, timestamp: float) -> Decision:
        """Decide one unit-cost request arriving at ``timestamp``."""
        timestamp = _check_timestamp(timestamp, self._last)
        if self._last is not None:
            refill = (timestamp - self._last) * self.rate_per_s
            self._tokens = min(self.capacity, self._tokens + refill)
        self._last = timestamp

        if self._tokens + _EPSILON >= 1:
            self._tokens = max(0.0, self._tokens - 1)
            return Decision(timestamp, True, 0.0, self._tokens)
        retry_after = (1 - self._tokens) / self.rate_per_s
        return Decision(timestamp, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window-counter limiter allowing ``limit`` requests per window.

    Windows are aligned to multiples of ``window_s``.  The estimated count at
    time ``t`` is ``previous * (1 - elapsed / window_s) + current`` where
    ``elapsed`` is the time since the current window started.
    """

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        if self.limit < 1:
            raise ValueError("limit must be at least 1 so a request can ever be allowed")
        self._window_index: int | None = None
        self._previous = 0
        self._current = 0
        self._last: float | None = None

    def allow(self, timestamp: float) -> Decision:
        """Decide one unit-cost request arriving at ``timestamp``."""
        timestamp = _check_timestamp(timestamp, self._last)
        self._last = timestamp
        self._advance(math.floor(timestamp / self.window_s))

        window_start = self._window_index * self.window_s
        elapsed = timestamp - window_start
        estimate = self._previous * (1 - elapsed / self.window_s) + self._current

        if estimate + 1 <= self.limit + _EPSILON:
            self._current += 1
            return Decision(timestamp, True, 0.0, max(0.0, self.limit - estimate - 1))
        retry_after = self._retry_after(window_start, timestamp)
        return Decision(timestamp, False, retry_after, max(0.0, self.limit - estimate))

    def _advance(self, index: int) -> None:
        if self._window_index is None:
            self._window_index = index
        elif index == self._window_index + 1:
            self._previous, self._current = self._current, 0
            self._window_index = index
        elif index > self._window_index + 1:
            self._previous, self._current = 0, 0
            self._window_index = index

    def _retry_after(self, window_start: float, timestamp: float) -> float:
        """Return the wait until ``estimate + 1 <= limit`` with no new traffic."""
        budget = self.limit - 1
        if self._current > budget:
            # Wait for the next window, where the current count becomes the
            # decaying previous count: current * (1 - e / window_s) <= budget.
            next_start = window_start + self.window_s
            offset = self.window_s * (1 - budget / self._current)
            return next_start + offset - timestamp
        # The previous window's weight must decay enough within this window.
        offset = self.window_s * (1 - (budget - self._current) / self._previous)
        return max(0.0, window_start + offset - timestamp)


def simulate(limiter: Limiter, timestamps: Iterable[float]) -> SimulationResult:
    """Replay ``timestamps`` against ``limiter`` and summarize the decisions.

    The whole trace is validated (finite, non-decreasing) before any request
    reaches the limiter, so an invalid trace leaves the limiter untouched.
    """
    trace = list(timestamps)
    previous: float | None = None
    for value in trace:
        previous = _check_timestamp(value, previous)

    decisions = tuple(limiter.allow(value) for value in trace)
    total = len(decisions)
    allowed = sum(1 for decision in decisions if decision.allowed)
    rejected = total - allowed
    return SimulationResult(
        decisions=decisions,
        total_requests=total,
        allowed_count=allowed,
        rejected_count=rejected,
        rejection_rate=rejected / total if total else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )


def _positive(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return float(value)


def _check_timestamp(value: float, previous: float | None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    if not math.isfinite(value):
        raise ValueError("timestamp must be finite")
    if previous is not None and value < previous:
        raise ValueError("timestamps must be non-decreasing")
    return float(value)
