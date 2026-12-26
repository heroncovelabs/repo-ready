"""Deterministic rate-limit simulators for API quotas.

Two classic limiters are modelled, both driven purely by caller-supplied
float timestamps (seconds) so simulations are reproducible and never read the
wall clock:

* :class:`TokenBucket` refills ``rate_per_s`` tokens per second up to
  ``capacity`` and absorbs bursts of up to ``capacity`` requests.
* :class:`SlidingWindowCounter` approximates a sliding window by weighting the
  previous fixed window's count by the fraction of it still overlapping the
  sliding window, plus the current fixed window's count.

:func:`simulate` replays a request trace against a limiter and returns the
per-request decisions together with aggregate rejection statistics.

Invalid parameters and non-monotonic timestamps fail closed with
``ValueError``; a rejected call never mutates limiter state.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

# Tolerance for float rounding so a request retried exactly ``retry_after_s``
# later is admitted.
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
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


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

    def try_acquire(self, now: float, cost: float = 1.0) -> Decision:
        """Consume ``cost`` tokens at time ``now`` if available."""
        now = _timestamp(now)
        cost = _positive("cost", cost)
        if cost > self.capacity:
            raise ValueError("cost exceeds capacity and can never be admitted")
        if self._last is not None and now < self._last:
            raise ValueError("timestamps must be non-decreasing")

        if self._last is not None:
            elapsed = now - self._last
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate_per_s)
        self._last = now

        if self._tokens + _EPSILON >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter over fixed windows aligned to ``t = 0``."""

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        self._window_index: int | None = None
        self._previous = 0.0
        self._current = 0.0
        self._last: float | None = None

    def try_acquire(self, now: float, cost: float = 1.0) -> Decision:
        """Count ``cost`` against the window at time ``now`` if within limit."""
        now = _timestamp(now)
        cost = _positive("cost", cost)
        if cost > self.limit:
            raise ValueError("cost exceeds limit and can never be admitted")
        if self._last is not None and now < self._last:
            raise ValueError("timestamps must be non-decreasing")
        self._last = now

        index = math.floor(now / self.window_s)
        if self._window_index is None or index > self._window_index + 1:
            self._previous = 0.0
            self._current = 0.0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0.0
        self._window_index = index

        window_start = index * self.window_s
        overlap = 1.0 - (now - window_start) / self.window_s
        estimate = self._previous * overlap + self._current

        if estimate + cost <= self.limit + _EPSILON:
            self._current += cost
            remaining = max(0.0, self.limit - estimate - cost)
            return Decision(now, True, 0.0, remaining)
        retry_at = self._earliest_admission(window_start, cost)
        remaining = max(0.0, self.limit - estimate)
        return Decision(now, False, max(0.0, retry_at - now), remaining)

    def _earliest_admission(self, window_start: float, cost: float) -> float:
        """Return the earliest time a request of ``cost`` would be admitted."""
        budget = self.limit - self._current - cost
        if budget >= 0:
            # The previous window's weight decays enough within this window.
            fraction = 1.0 - budget / self._previous
            return window_start + fraction * self.window_s
        # Wait for the next window, where the current count becomes "previous".
        fraction = 1.0 - (self.limit - cost) / self._current
        return window_start + self.window_s + fraction * self.window_s


def simulate(
    limiter: TokenBucket | SlidingWindowCounter,
    timestamps: Iterable[float],
    cost: float = 1.0,
) -> SimulationResult:
    """Replay request ``timestamps`` against ``limiter``.

    The whole trace is validated before any request is applied, so an invalid
    trace raises ``ValueError`` without mutating the limiter.
    """
    trace = [_timestamp(value) for value in timestamps]
    for earlier, later in zip(trace, trace[1:]):
        if later < earlier:
            raise ValueError("trace timestamps must be non-decreasing")

    decisions = tuple(limiter.try_acquire(now, cost) for now in trace)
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
