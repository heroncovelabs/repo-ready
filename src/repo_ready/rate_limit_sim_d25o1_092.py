"""Deterministic rate-limit simulators for API quotas.

Two classic limiters are modelled, both driven purely by explicit float
timestamps (seconds) supplied by the caller, never by the wall clock, so a
trace always replays to the same decisions:

* :class:`TokenBucket` holds up to ``capacity`` tokens, refilled continuously
  at ``rate_per_s``.  Each request consumes one token; bursts up to
  ``capacity`` are absorbed immediately.
* :class:`SlidingWindowCounter` allows ``limit`` requests per ``window_s``
  seconds.  Windows are aligned to multiples of ``window_s`` and the previous
  window's count is weighted by how much of it still overlaps the sliding
  window ending at the request time.

Every request yields a :class:`Decision` with the allow/deny outcome, the
``retry_after_s`` delay until the same request would be allowed (``0.0`` when
allowed), and the remaining quota after the decision.  :func:`simulate` runs a
whole trace and adds aggregate rejection statistics.

Invalid parameters and non-monotonic timestamps raise ``ValueError`` before
any limiter state is changed.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

# Tolerance absorbing float rounding so a request retried exactly after
# ``retry_after_s`` is allowed rather than missing by a few ulps.
_EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request at ``timestamp``."""

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions for a trace plus aggregate rejection stats."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


class Limiter(Protocol):
    def allow(self, timestamp: float) -> Decision: ...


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
    """Token bucket that starts full and refills at ``rate_per_s``."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _positive_number("rate_per_s", rate_per_s)
        self.capacity = _positive_number("capacity", capacity)
        if self.capacity < 1:
            raise ValueError("capacity must be at least 1 so a request can ever be allowed")
        self._tokens = self.capacity
        self._last: float | None = None

    def allow(self, timestamp: float) -> Decision:
        now = _timestamp(timestamp)
        if self._last is not None:
            if now < self._last:
                raise ValueError("timestamps must be non-decreasing")
            refill = (now - self._last) * self.rate_per_s
            self._tokens = min(self.capacity, self._tokens + refill)
        self._last = now

        if self._tokens + _EPSILON >= 1:
            self._tokens = max(0.0, self._tokens - 1)
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (1 - self._tokens) / self.rate_per_s
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter allowing ``limit`` requests per ``window_s``."""

    def __init__(self, limit: int, window_s: float) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer")
        self.limit = limit
        self.window_s = _positive_number("window_s", window_s)
        self._window_index: int | None = None
        self._previous = 0
        self._current = 0
        self._last: float | None = None

    def allow(self, timestamp: float) -> Decision:
        now = _timestamp(timestamp)
        if self._last is not None and now < self._last:
            raise ValueError("timestamps must be non-decreasing")
        self._last = now
        self._advance(math.floor(now / self.window_s))

        window_start = self._window_index * self.window_s
        elapsed = now - window_start
        weighted = self._previous * (1 - elapsed / self.window_s) + self._current

        if weighted + 1 <= self.limit + _EPSILON:
            self._current += 1
            return Decision(now, True, 0.0, max(0.0, self.limit - weighted - 1))
        retry_after = self._retry_after(window_start, now)
        return Decision(now, False, retry_after, max(0.0, self.limit - weighted))

    def _advance(self, index: int) -> None:
        if self._window_index is None or index > self._window_index + 1:
            self._previous = 0
            self._current = 0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0
        self._window_index = index

    def _retry_after(self, window_start: float, now: float) -> float:
        """Earliest delay after which ``previous * overlap + current + 1 <= limit``."""
        headroom = self.limit - self._current - 1
        if headroom >= 0:
            # Wait inside the current window until the previous window's
            # weight decays enough; ``previous`` is non-zero when denied here.
            elapsed_needed = self.window_s * (1 - headroom / self._previous)
            return max(0.0, window_start + elapsed_needed - now)
        # Current window is full: it becomes the weighted previous window.
        elapsed_needed = self.window_s * (1 - (self.limit - 1) / self._current)
        return max(0.0, window_start + self.window_s + elapsed_needed - now)


def simulate(limiter: Limiter, timestamps: Iterable[float]) -> SimulationResult:
    """Replay ``timestamps`` against ``limiter`` and summarise the decisions.

    The whole trace is validated (finite, non-decreasing) before the limiter
    is touched, so an invalid trace leaves the limiter unchanged.
    """
    trace = [_timestamp(value) for value in timestamps]
    for earlier, later in zip(trace, trace[1:]):
        if later < earlier:
            raise ValueError("timestamps must be non-decreasing")

    decisions = tuple(limiter.allow(now) for now in trace)
    allowed = sum(1 for decision in decisions if decision.allowed)
    rejected = len(decisions) - allowed
    return SimulationResult(
        decisions=decisions,
        total=len(decisions),
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / len(decisions) if decisions else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
