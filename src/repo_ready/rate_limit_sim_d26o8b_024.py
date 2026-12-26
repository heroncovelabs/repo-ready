"""Deterministic rate-limit simulators for API quotas.

Two classic limiters are provided, both driven purely by explicit float
timestamps (seconds) supplied by the caller, so simulations never consult the
wall clock and are fully reproducible:

* :class:`TokenBucket` holds up to ``capacity`` tokens and refills them
  continuously at ``refill_rate_per_s``.  Bursts up to the capacity are
  absorbed immediately; afterwards requests are admitted at the refill rate.
* :class:`SlidingWindowCounter` approximates a sliding window of
  ``window_s`` seconds by weighting the previous fixed window's count by the
  fraction of it still overlapping the sliding window, plus the current
  window's count.  Windows are aligned to multiples of ``window_s``.

Each request costs one unit.  :func:`simulate` replays a trace of request
timestamps against a limiter and returns per-request decisions together with
aggregate rejection statistics.

Invalid parameters and non-monotonic or non-finite timestamps fail closed
with ``ValueError`` before any limiter state is changed.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

# Tolerance for float rounding when comparing token or count budgets, so that
# a request retried exactly ``retry_after_s`` later is admitted.
_EPS = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request.

    ``retry_after_s`` is ``0.0`` for admitted requests and otherwise the
    minimum wait after which the same request would be admitted, assuming no
    other traffic.  ``remaining`` is the budget left after the decision.
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions and aggregate statistics for a trace."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


class Limiter(Protocol):
    def acquire(self, timestamp: float) -> Decision: ...


def _positive(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return number


def _timestamp(value: object, last: float | None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    ts = float(value)
    if not math.isfinite(ts):
        raise ValueError("timestamp must be finite")
    if last is not None and ts < last:
        raise ValueError("timestamps must be non-decreasing")
    return ts


class TokenBucket:
    """Token bucket starting full with ``capacity`` tokens."""

    def __init__(self, capacity: float, refill_rate_per_s: float) -> None:
        self.capacity = _positive("capacity", capacity)
        if self.capacity < 1:
            raise ValueError("capacity must be at least 1 to admit any request")
        self.refill_rate_per_s = _positive("refill_rate_per_s", refill_rate_per_s)
        self._tokens = self.capacity
        self._last: float | None = None

    def acquire(self, timestamp: float) -> Decision:
        ts = _timestamp(timestamp, self._last)
        if self._last is not None:
            elapsed = ts - self._last
            self._tokens = min(self.capacity, self._tokens + elapsed * self.refill_rate_per_s)
        self._last = ts

        if self._tokens + _EPS >= 1.0:
            self._tokens = max(0.0, self._tokens - 1.0)
            return Decision(ts, True, 0.0, self._tokens)
        retry_after = (1.0 - self._tokens) / self.refill_rate_per_s
        return Decision(ts, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter admitting at most ``limit`` requests per window."""

    def __init__(self, limit: int, window_s: float) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError("limit must be an integer")
        if limit <= 0:
            raise ValueError("limit must be positive")
        self.limit = limit
        self.window_s = _positive("window_s", window_s)
        self._window_index: int | None = None
        self._previous = 0
        self._current = 0
        self._last: float | None = None

    def _advance(self, ts: float) -> float:
        """Roll windows forward to ``ts`` and return the elapsed time in the window."""
        index = math.floor(ts / self.window_s)
        if self._window_index is None or index > self._window_index + 1:
            self._previous = 0
            self._current = 0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0
        self._window_index = index
        return ts - index * self.window_s

    def _estimate(self, elapsed: float) -> float:
        weight = max(0.0, 1.0 - elapsed / self.window_s)
        return self._previous * weight + self._current

    def _retry_after(self, elapsed: float) -> float:
        headroom = self.limit - self._current - 1
        if headroom >= 0:
            # The previous window's weight decays enough within this window.
            needed = self.window_s * (1.0 - headroom / self._previous)
            return max(0.0, needed - elapsed)
        # Wait for the next window, where the current count becomes "previous".
        needed_next = self.window_s * (1.0 - (self.limit - 1) / self._current)
        return (self.window_s - elapsed) + max(0.0, needed_next)

    def acquire(self, timestamp: float) -> Decision:
        ts = _timestamp(timestamp, self._last)
        self._last = ts
        elapsed = self._advance(ts)
        estimate = self._estimate(elapsed)

        if estimate + 1.0 <= self.limit + _EPS:
            self._current += 1
            remaining = max(0.0, self.limit - (estimate + 1.0))
            return Decision(ts, True, 0.0, remaining)
        remaining = max(0.0, self.limit - estimate)
        return Decision(ts, False, self._retry_after(elapsed), remaining)


def simulate(limiter: Limiter, timestamps: Sequence[float]) -> SimulationResult:
    """Replay ``timestamps`` against ``limiter`` and summarise the decisions.

    The whole trace is validated before the limiter is touched, so an invalid
    trace raises ``ValueError`` without partially consuming the quota.
    """
    last: float | None = None
    for value in timestamps:
        last = _timestamp(value, last)

    decisions = tuple(limiter.acquire(ts) for ts in timestamps)
    total = len(decisions)
    allowed = sum(1 for decision in decisions if decision.allowed)
    rejected = total - allowed
    return SimulationResult(
        decisions=decisions,
        total=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / total if total else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
