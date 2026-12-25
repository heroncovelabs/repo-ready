"""Deterministic rate-limit simulators for API quotas.

Two classic limiters are modelled, both driven purely by explicit float
timestamps (seconds) supplied by the caller, so simulations never consult the
wall clock and always produce the same result for the same trace:

* :class:`TokenBucket` refills ``rate_per_s`` tokens per second up to
  ``capacity``; a request is admitted when it can take ``cost`` tokens.
* :class:`SlidingWindowCounter` approximates a sliding window by weighting the
  previous fixed window's count by how much of it still overlaps the sliding
  window, plus the current fixed window's count.

:func:`simulate` replays a trace of request timestamps through a limiter and
returns per-request decisions plus aggregate rejection statistics.  Invalid
parameters and non-monotonic timestamps fail closed with ``ValueError``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

# Absorbs float rounding so that retrying exactly ``retry_after_s`` later is
# admitted (e.g. 0.1 + 0.2 tokens must satisfy a cost of 0.3).
_EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of one request: admission, wait before retrying, quota left."""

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
    max_retry_after_s: float


class Limiter(Protocol):
    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision: ...


def _positive(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return float(value)


def _timestamp(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    if not math.isfinite(value):
        raise ValueError("timestamp must be finite")
    return float(value)


class TokenBucket:
    """Token bucket that starts full and refills continuously."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _positive("rate_per_s", rate_per_s)
        self.capacity = _positive("capacity", capacity)
        self._tokens = self.capacity
        self._last: float | None = None

    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Try to take ``cost`` tokens at ``timestamp``."""
        now = _timestamp(timestamp)
        cost = _positive("cost", cost)
        if cost > self.capacity:
            raise ValueError("cost must not exceed capacity")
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
    """Sliding-window counter admitting at most ``limit`` cost per window."""

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        self._window_index: int | None = None
        self._previous = 0.0
        self._current = 0.0
        self._last: float | None = None

    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Try to record ``cost`` units at ``timestamp``."""
        now = _timestamp(timestamp)
        cost = _positive("cost", cost)
        if cost > self.limit:
            raise ValueError("cost must not exceed limit")
        if self._last is not None and now < self._last:
            raise ValueError("timestamps must be non-decreasing")
        self._last = now
        self._advance(math.floor(now / self.window_s))

        window_start = self._window_index * self.window_s
        elapsed = now - window_start
        estimate = self._previous * (1.0 - elapsed / self.window_s) + self._current
        if estimate + cost <= self.limit + _EPSILON:
            self._current += cost
            return Decision(now, True, 0.0, max(0.0, self.limit - estimate - cost))
        retry_at = self._retry_at(window_start, cost)
        return Decision(now, False, max(0.0, retry_at - now), max(0.0, self.limit - estimate))

    def _advance(self, index: int) -> None:
        if self._window_index is None or index - self._window_index > 1:
            self._previous = 0.0
            self._current = 0.0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0.0
        self._window_index = index

    def _retry_at(self, window_start: float, cost: float) -> float:
        """Earliest timestamp at which ``cost`` fits, assuming no other traffic."""
        headroom = self.limit - self._current - cost
        if headroom >= 0 and self._previous > 0:
            # The previous window's weight decays linearly within this window.
            return window_start + self.window_s * (1.0 - headroom / self._previous)
        # Wait for the next window, where the current count becomes "previous".
        next_start = window_start + self.window_s
        headroom = self.limit - cost
        fraction = max(0.0, 1.0 - headroom / self._current)
        return next_start + self.window_s * fraction


def simulate(limiter: Limiter, trace: Iterable[float], cost: float = 1.0) -> SimulationResult:
    """Replay request ``trace`` timestamps through ``limiter``.

    The whole trace is validated before any request is applied, so a
    malformed or non-monotonic trace raises ``ValueError`` without partially
    mutating the limiter.
    """
    timestamps = [_timestamp(value) for value in trace]
    for earlier, later in zip(timestamps, timestamps[1:]):
        if later < earlier:
            raise ValueError("trace timestamps must be non-decreasing")
    _positive("cost", cost)

    decisions = tuple(limiter.acquire(ts, cost) for ts in timestamps)
    allowed = sum(1 for decision in decisions if decision.allowed)
    total = len(decisions)
    rejected = total - allowed
    return SimulationResult(
        decisions=decisions,
        total=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / total if total else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
