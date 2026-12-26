"""Deterministic rate-limit simulators for API quotas.

Two classic limiters are provided, both driven purely by explicit float
timestamps (seconds) supplied by the caller, so results never depend on the
wall clock:

* :class:`TokenBucket` refills ``rate_per_s`` tokens per second up to
  ``capacity``; each request consumes one token.
* :class:`SlidingWindowCounter` approximates a rolling window by weighting the
  previous fixed window's count by how much of it still overlaps the rolling
  window, plus the current fixed window's count.

:func:`simulate` replays a request trace through a limiter and returns the
per-request decisions together with aggregate rejection statistics.

All parameters and timestamps are validated fail-closed: anything that is not
a positive finite rate/capacity, or a finite non-decreasing timestamp, raises
:class:`ValueError` before limiter state is touched.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

# Tolerance for float comparisons so that e.g. ten refills of 0.1 tokens
# count as one whole token.
_EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request."""

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions plus aggregate rejection statistics."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    denied: int
    rejection_rate: float
    max_retry_after_s: float


class Limiter(Protocol):
    def attempt(self, timestamp: float) -> Decision: ...


def _require_positive(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return float(value)


def _require_timestamp(value: float, previous: float | None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    if not math.isfinite(value):
        raise ValueError("timestamp must be finite")
    if previous is not None and value < previous:
        raise ValueError("timestamps must be non-decreasing")
    return float(value)


class TokenBucket:
    """Token bucket that starts full and refills continuously."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _require_positive("rate_per_s", rate_per_s)
        self.capacity = _require_positive("capacity", capacity)
        if self.capacity < 1:
            raise ValueError("capacity must be at least one token")
        self.tokens = self.capacity
        self._last: float | None = None

    def attempt(self, timestamp: float) -> Decision:
        now = _require_timestamp(timestamp, self._last)
        if self._last is not None:
            elapsed = now - self._last
            self.tokens = min(self.capacity, self.tokens + elapsed * self.rate_per_s)
        self._last = now

        if self.tokens + _EPSILON >= 1.0:
            self.tokens = max(0.0, self.tokens - 1.0)
            return Decision(now, True, 0.0, self.tokens)
        retry_after = (1.0 - self.tokens) / self.rate_per_s
        return Decision(now, False, retry_after, self.tokens)


class SlidingWindowCounter:
    """Sliding-window counter over fixed windows aligned at multiples of ``window_s``."""

    def __init__(self, limit: int, window_s: float) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer")
        self.limit = limit
        self.window_s = _require_positive("window_s", window_s)
        self._window_index: int | None = None
        self._current = 0
        self._previous = 0
        self._last: float | None = None

    def _advance(self, now: float) -> None:
        index = math.floor(now / self.window_s)
        if self._window_index is None or index > self._window_index + 1:
            self._previous = 0
            self._current = 0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0
        self._window_index = index

    def attempt(self, timestamp: float) -> Decision:
        now = _require_timestamp(timestamp, self._last)
        self._last = now
        self._advance(now)

        assert self._window_index is not None
        elapsed = now - self._window_index * self.window_s
        previous_weight = 1.0 - elapsed / self.window_s
        estimate = self._previous * previous_weight + self._current

        if estimate + 1.0 <= self.limit + _EPSILON:
            self._current += 1
            remaining = max(0.0, self.limit - estimate - 1.0)
            return Decision(now, True, 0.0, remaining)
        remaining = max(0.0, self.limit - estimate)
        return Decision(now, False, self._retry_after(elapsed), remaining)

    def _retry_after(self, elapsed: float) -> float:
        """Seconds until the estimate leaves room for one more request."""
        headroom = self.limit - 1 - self._current
        if headroom >= 0:
            # The current window has room; wait for the previous window's
            # weight to decay enough.  Denial implies ``self._previous > 0``.
            needed_fraction = 1.0 - headroom / self._previous
            return needed_fraction * self.window_s - elapsed
        # The current window is full; it becomes the previous window at the
        # next boundary and must then decay below ``limit - 1``.
        needed_fraction = 1.0 - (self.limit - 1) / self._current
        return (self.window_s - elapsed) + needed_fraction * self.window_s


def simulate(limiter: Limiter, timestamps: Iterable[float]) -> SimulationResult:
    """Replay ``timestamps`` through ``limiter`` and summarise the decisions.

    The whole trace is validated before any request is applied, so an invalid
    trace leaves the limiter untouched.
    """
    trace: list[float] = []
    previous: float | None = None
    for value in timestamps:
        previous = _require_timestamp(value, previous)
        trace.append(previous)

    decisions = tuple(limiter.attempt(t) for t in trace)
    allowed = sum(1 for d in decisions if d.allowed)
    denied = len(decisions) - allowed
    return SimulationResult(
        decisions=decisions,
        total=len(decisions),
        allowed=allowed,
        denied=denied,
        rejection_rate=denied / len(decisions) if decisions else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
