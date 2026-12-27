"""Deterministic rate-limit simulators for API quotas.

Two classic limiters are provided, both driven entirely by caller-supplied
float timestamps (seconds) so simulations are reproducible and never consult
the wall clock:

* :class:`TokenBucket` holds up to ``capacity`` tokens and refills
  continuously at ``rate_per_s``.  Bursts up to ``capacity`` are absorbed
  immediately; sustained traffic is limited to the refill rate.
* :class:`SlidingWindowCounter` approximates a sliding window by weighting the
  previous fixed window's count by the fraction of it still overlapping the
  sliding window, plus the current window's count.  Windows are aligned to
  multiples of ``window_s`` starting at timestamp ``0``.

Every decision reports whether the request was allowed, how long the caller
must wait before an identical request would be allowed (``retry_after_s``),
and the capacity remaining afterwards.  :func:`simulate` runs a whole trace
and adds aggregate rejection statistics.

Invalid parameters and non-monotonic timestamps fail closed with
``ValueError`` before any limiter state is modified.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

# Tolerance absorbing float rounding, so that waiting exactly ``retry_after_s``
# (or exactly one refill interval) is always enough for the request to pass.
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
    allowed_count: int
    rejected_count: int
    rejection_rate: float
    max_retry_after_s: float


class TokenBucket:
    """Token-bucket limiter that starts full."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _positive("rate_per_s", rate_per_s)
        self.capacity = _positive("capacity", capacity)
        self._tokens = self.capacity
        self._last_t: float | None = None

    @property
    def tokens(self) -> float:
        """Tokens available as of the last processed timestamp."""
        return self._tokens

    @property
    def last_timestamp(self) -> float | None:
        """Timestamp of the most recent request, or ``None`` if none yet."""
        return self._last_t

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Try to consume ``cost`` tokens at ``timestamp``."""
        t = _timestamp(timestamp, self._last_t)
        cost = _cost(cost, self.capacity, "capacity")
        if self._last_t is not None:
            refill = (t - self._last_t) * self.rate_per_s
            self._tokens = min(self.capacity, self._tokens + refill)
        self._last_t = t

        if self._tokens + _EPSILON >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(t, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(t, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window-counter limiter allowing ``limit`` requests per window."""

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        self._window_index: int | None = None
        self._previous = 0.0
        self._current = 0.0
        self._last_t: float | None = None

    @property
    def last_timestamp(self) -> float | None:
        """Timestamp of the most recent request, or ``None`` if none yet."""
        return self._last_t

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Try to record a request of weight ``cost`` at ``timestamp``."""
        t = _timestamp(timestamp, self._last_t)
        cost = _cost(cost, self.limit, "limit")
        self._advance(t)
        self._last_t = t

        elapsed = t - self._window_index * self.window_s
        estimate = self._estimate(elapsed)
        if estimate + cost <= self.limit + _EPSILON:
            self._current += cost
            remaining = max(0.0, self.limit - (estimate + cost))
            return Decision(t, True, 0.0, remaining)
        remaining = max(0.0, self.limit - estimate)
        return Decision(t, False, self._retry_after(elapsed, cost), remaining)

    def _advance(self, t: float) -> None:
        index = math.floor(t / self.window_s)
        if self._window_index is None or index > self._window_index + 1:
            self._previous = 0.0
            self._current = 0.0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0.0
        self._window_index = index

    def _estimate(self, elapsed: float) -> float:
        overlap = 1.0 - elapsed / self.window_s
        return self._previous * overlap + self._current

    def _retry_after(self, elapsed: float, cost: float) -> float:
        # Within the current window, wait until the previous window's weight
        # has decayed enough to make room for ``cost``.
        room = self.limit - self._current - cost
        if room >= 0 and self._previous > 0:
            needed = self.window_s * (1.0 - room / self._previous)
            if needed < self.window_s:
                return max(0.0, needed - elapsed)
        # Otherwise wait for the next window, where today's count becomes the
        # decaying previous count and must shrink to leave room for ``cost``.
        until_next = self.window_s - elapsed
        if self._current <= 0:
            return until_next
        needed = self.window_s * (1.0 - (self.limit - cost) / self._current)
        return until_next + max(0.0, needed)


def simulate(
    limiter: TokenBucket | SlidingWindowCounter,
    timestamps: Iterable[float],
    cost: float = 1.0,
) -> SimulationResult:
    """Run every request in ``timestamps`` through ``limiter``.

    The whole trace is validated (finite, non-decreasing, not earlier than any
    request the limiter has already seen) before any request is applied, so an
    invalid trace leaves the limiter untouched.
    """
    trace = list(timestamps)
    previous = limiter.last_timestamp
    for value in trace:
        previous = _timestamp(value, previous)

    decisions = tuple(limiter.request(t, cost) for t in trace)
    total = len(decisions)
    allowed = sum(1 for decision in decisions if decision.allowed)
    rejected = total - allowed
    return SimulationResult(
        decisions=decisions,
        total=total,
        allowed_count=allowed,
        rejected_count=rejected,
        rejection_rate=rejected / total if total else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )


def _number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _positive(name: str, value: object) -> float:
    number = _number(name, value)
    if number <= 0:
        raise ValueError(f"{name} must be positive")
    return number


def _timestamp(value: object, previous: float | None) -> float:
    t = _number("timestamp", value)
    if previous is not None and t < previous:
        raise ValueError("timestamps must be non-decreasing")
    return t


def _cost(value: object, maximum: float, maximum_name: str) -> float:
    cost = _positive("cost", value)
    if cost > maximum:
        raise ValueError(f"cost must not exceed {maximum_name}")
    return cost
