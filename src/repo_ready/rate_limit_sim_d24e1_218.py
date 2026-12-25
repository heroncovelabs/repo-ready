"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven purely by explicit float timestamps
(seconds) supplied by the caller; no wall clock is ever consulted:

* :class:`TokenBucket` holds up to ``capacity`` tokens and refills
  continuously at ``rate_per_s``.  A request is allowed when enough tokens are
  available and consumes ``cost`` tokens.
* :class:`SlidingWindowCounter` approximates a sliding window of ``window_s``
  seconds by weighting the previous fixed window's count by the fraction of it
  still overlapping the sliding window, plus the current window's count.

Denied requests consume nothing.  Each decision reports ``retry_after_s``, the
delay after which the same request would be allowed if no other requests
arrive, and the ``remaining`` quota after the decision.

:func:`simulate` replays a trace of non-decreasing timestamps through a
limiter and returns per-request decisions with aggregate rejection stats.
Invalid parameters and non-monotonic timestamps fail closed with
``ValueError`` before any limiter state is changed.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

# Tolerance absorbing float rounding so a request retried exactly after
# ``retry_after_s`` is allowed.
_EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of one request submitted to a limiter."""

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationReport:
    """Result of :func:`simulate`."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


class Limiter(Protocol):
    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision: ...


def _require_positive(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return float(value)


def _require_timestamp(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    if not math.isfinite(value):
        raise ValueError("timestamp must be finite")
    return float(value)


class TokenBucket:
    """Token-bucket limiter; the bucket starts full."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _require_positive("rate_per_s", rate_per_s)
        self.capacity = _require_positive("capacity", capacity)
        self._tokens = self.capacity
        self._last: float | None = None

    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        now = _require_timestamp(timestamp)
        cost = _require_positive("cost", cost)
        if cost > self.capacity:
            raise ValueError("cost exceeds capacity and can never be allowed")
        if self._last is not None:
            if now < self._last:
                raise ValueError("timestamps must be non-decreasing")
            elapsed = now - self._last
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate_per_s)
        self._last = now

        if self._tokens + _EPSILON >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window-counter limiter allowing ``limit`` units per ``window_s``."""

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _require_positive("limit", limit)
        self.window_s = _require_positive("window_s", window_s)
        self._window_index: int | None = None
        self._window_start: float | None = None
        self._previous = 0.0
        self._current = 0.0
        self._last: float | None = None

    def _advance(self, now: float) -> None:
        # Track windows by integer index so adjacency checks are exact even
        # when ``window_s`` is not representable as a binary float.
        index = math.floor(now / self.window_s)
        if self._window_index is not None and index != self._window_index:
            self._previous = self._current if index == self._window_index + 1 else 0.0
            self._current = 0.0
        self._window_index = index
        self._window_start = index * self.window_s

    def _weight(self, now: float) -> float:
        """Fraction of the previous window still inside the sliding window."""
        assert self._window_start is not None
        return 1.0 - (now - self._window_start) / self.window_s

    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        now = _require_timestamp(timestamp)
        cost = _require_positive("cost", cost)
        if cost > self.limit:
            raise ValueError("cost exceeds limit and can never be allowed")
        if self._last is not None and now < self._last:
            raise ValueError("timestamps must be non-decreasing")
        self._last = now
        self._advance(now)
        assert self._window_start is not None

        estimate = self._previous * self._weight(now) + self._current
        if estimate + cost <= self.limit + _EPSILON:
            self._current += cost
            remaining = max(0.0, self.limit - estimate - cost)
            return Decision(now, True, 0.0, remaining)
        return Decision(now, False, self._retry_after(now, cost), max(0.0, self.limit - estimate))

    def _retry_after(self, now: float, cost: float) -> float:
        assert self._window_start is not None
        if self._current + cost <= self.limit:
            # The previous window's weight decays enough within this window.
            offset = self.window_s * (1.0 - (self.limit - self._current - cost) / self._previous)
            return self._window_start + offset - now
        # Wait for the next window, where the current count becomes the
        # decaying previous count.
        offset = self.window_s * (1.0 - (self.limit - cost) / self._current)
        return self._window_start + self.window_s + offset - now


def simulate(limiter: Limiter, trace: Sequence[float], cost: float = 1.0) -> SimulationReport:
    """Replay ``trace`` timestamps through ``limiter``.

    The whole trace is validated before the limiter is touched, so an invalid
    trace leaves the limiter state unchanged.
    """
    timestamps = [_require_timestamp(value) for value in trace]
    for earlier, later in zip(timestamps, timestamps[1:]):
        if later < earlier:
            raise ValueError("trace timestamps must be non-decreasing")
    _require_positive("cost", cost)

    decisions = tuple(limiter.acquire(now, cost) for now in timestamps)
    total = len(decisions)
    allowed = sum(1 for decision in decisions if decision.allowed)
    rejected = total - allowed
    return SimulationReport(
        decisions=decisions,
        total=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / total if total else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
