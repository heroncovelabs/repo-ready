"""Deterministic rate-limit simulators for API quotas.

Two classic limiters are modelled:

* :class:`TokenBucket` holds up to ``capacity`` tokens and refills
  continuously at ``refill_rate_per_s``.  A full bucket absorbs a burst of
  ``capacity`` requests at once.
* :class:`SlidingWindowCounter` approximates a sliding window by weighting
  the previous fixed window's count by how much of it still overlaps the
  sliding window ending at the request time.

Both limiters are driven purely by explicit float timestamps (seconds); they
never read the wall clock, so a trace always produces the same decisions.
:func:`simulate` replays a trace of request timestamps and returns
per-request decisions plus aggregate rejection statistics.

Invalid parameters and out-of-order timestamps fail closed with
``ValueError`` before any limiter state is changed.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

# Tolerance for float rounding so a retry at ``ts + retry_after_s`` succeeds.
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
    denied: int
    rejection_rate: float
    max_retry_after_s: float


class Limiter(Protocol):
    @property
    def last_timestamp(self) -> float | None: ...

    def request(self, timestamp: float, cost: float = 1.0) -> Decision: ...


class TokenBucket:
    """Token bucket that starts full and refills continuously."""

    def __init__(self, capacity: float, refill_rate_per_s: float) -> None:
        self.capacity = _positive_finite("capacity", capacity)
        self.refill_rate_per_s = _positive_finite("refill_rate_per_s", refill_rate_per_s)
        self._tokens = self.capacity
        self._last: float | None = None

    @property
    def last_timestamp(self) -> float | None:
        return self._last

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Try to spend ``cost`` tokens at ``timestamp``."""
        ts = _check_timestamp(timestamp, self._last)
        cost = _check_cost(cost, self.capacity)
        if self._last is not None:
            refill = (ts - self._last) * self.refill_rate_per_s
            self._tokens = min(self.capacity, self._tokens + refill)
        self._last = ts
        if self._tokens + _EPS >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(ts, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.refill_rate_per_s
        return Decision(ts, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter allowing ``limit`` requests per ``window_s``.

    Windows are aligned to multiples of ``window_s``.  The estimated count at
    time ``t`` is ``previous * (1 - elapsed / window_s) + current`` where
    ``elapsed`` is the time since the current window started.
    """

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _positive_finite("limit", limit)
        self.window_s = _positive_finite("window_s", window_s)
        self._index: int | None = None
        self._previous = 0.0
        self._current = 0.0
        self._last: float | None = None

    @property
    def last_timestamp(self) -> float | None:
        return self._last

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Try to record a request of weight ``cost`` at ``timestamp``."""
        ts = _check_timestamp(timestamp, self._last)
        cost = _check_cost(cost, self.limit)
        self._roll(ts)
        self._last = ts
        elapsed = ts - self._index * self.window_s
        estimate = self._previous * max(0.0, 1.0 - elapsed / self.window_s) + self._current
        if estimate + cost <= self.limit + _EPS:
            self._current += cost
            return Decision(ts, True, 0.0, max(0.0, self.limit - estimate - cost))
        retry_after = self._retry_after(elapsed, cost)
        return Decision(ts, False, retry_after, max(0.0, self.limit - estimate))

    def _roll(self, ts: float) -> None:
        index = math.floor(ts / self.window_s)
        if self._index is None:
            self._index = index
        elif index > self._index:
            self._previous = self._current if index - self._index == 1 else 0.0
            self._current = 0.0
            self._index = index

    def _retry_after(self, elapsed: float, cost: float) -> float:
        headroom = self.limit - self._current - cost
        if headroom >= -_EPS and self._previous > 0:
            # The previous window's weight decays enough within this window.
            needed = self.window_s * (1.0 - max(0.0, headroom) / self._previous)
            return max(0.0, needed - elapsed)
        # Wait for the next window, where the current count becomes "previous".
        to_next = self.window_s - elapsed
        needed = self.window_s * (1.0 - (self.limit - cost) / self._current)
        return to_next + max(0.0, needed)


def simulate(limiter: Limiter, timestamps: Iterable[float], cost: float = 1.0) -> SimulationResult:
    """Replay request ``timestamps`` through ``limiter`` and collect stats.

    The whole trace is validated before the limiter is touched, so an
    invalid trace raises ``ValueError`` without partially consuming quota.
    """
    trace = list(timestamps)
    previous = limiter.last_timestamp
    for value in trace:
        previous = _check_timestamp(value, previous)
    decisions = tuple(limiter.request(ts, cost) for ts in trace)
    allowed = sum(1 for decision in decisions if decision.allowed)
    denied = len(decisions) - allowed
    return SimulationResult(
        decisions=decisions,
        total=len(decisions),
        allowed=allowed,
        denied=denied,
        rejection_rate=denied / len(decisions) if decisions else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )


def _positive_finite(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return number


def _check_cost(cost: object, maximum: float) -> float:
    number = _positive_finite("cost", cost)
    if number > maximum:
        raise ValueError("cost exceeds limiter capacity and can never be allowed")
    return number


def _check_timestamp(timestamp: object, previous: float | None) -> float:
    if isinstance(timestamp, bool) or not isinstance(timestamp, (int, float)):
        raise ValueError("timestamp must be a number")
    ts = float(timestamp)
    if not math.isfinite(ts):
        raise ValueError("timestamp must be finite")
    if previous is not None and ts < previous:
        raise ValueError("timestamps must be non-decreasing")
    return ts
