"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven purely by caller-supplied float
timestamps (seconds) so simulations are reproducible and never consult the
wall clock:

* :class:`TokenBucket` starts full at ``capacity`` tokens and refills
  continuously at ``rate_per_s`` tokens per second, absorbing bursts up to its
  capacity.
* :class:`SlidingWindowCounter` approximates a sliding window by weighting the
  previous fixed window's count by how much of it still overlaps the sliding
  window, and allows at most ``limit`` units per ``window_s`` seconds.

:func:`simulate` replays a request trace against a limiter and returns the
per-request decisions together with aggregate rejection statistics.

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
    """Outcome of one request: ``retry_after_s`` is 0.0 when allowed."""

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
    def request(self, timestamp: float, cost: float = 1.0) -> Decision: ...

    @property
    def last_timestamp(self) -> float | None: ...


def _require_positive(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return float(value)


def _require_timestamp(value: object, last: float | None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    if not math.isfinite(value):
        raise ValueError("timestamp must be finite")
    if last is not None and value < last:
        raise ValueError("timestamps must be monotonically non-decreasing")
    return float(value)


def _require_cost(cost: object, maximum: float, maximum_name: str) -> float:
    cost = _require_positive("cost", cost)
    if cost > maximum:
        raise ValueError(f"cost must not exceed {maximum_name}")
    return cost


class TokenBucket:
    """Token bucket holding up to ``capacity`` tokens refilled at ``rate_per_s``."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _require_positive("rate_per_s", rate_per_s)
        self.capacity = _require_positive("capacity", capacity)
        self._tokens = self.capacity
        self._last: float | None = None

    @property
    def last_timestamp(self) -> float | None:
        return self._last

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Consume ``cost`` tokens at ``timestamp`` if available."""
        now = _require_timestamp(timestamp, self._last)
        cost = _require_cost(cost, self.capacity, "capacity")
        if self._last is not None:
            refill = (now - self._last) * self.rate_per_s
            self._tokens = min(self.capacity, self._tokens + refill)
        self._last = now

        if self._tokens + _EPSILON >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter allowing ``limit`` units per ``window_s`` seconds.

    Fixed windows are aligned to multiples of ``window_s``.  The estimated
    usage at time ``t`` is ``previous * (1 - elapsed / window_s) + current``
    where ``elapsed`` is the time since the current fixed window started.
    Denied requests are not counted.
    """

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _require_positive("limit", limit)
        self.window_s = _require_positive("window_s", window_s)
        self._window_index: int | None = None
        self._previous = 0.0
        self._current = 0.0
        self._last: float | None = None

    @property
    def last_timestamp(self) -> float | None:
        return self._last

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Count ``cost`` units at ``timestamp`` if the estimate stays within limit."""
        now = _require_timestamp(timestamp, self._last)
        cost = _require_cost(cost, self.limit, "limit")
        self._advance(now)
        self._last = now

        elapsed = now - self._window_index * self.window_s
        estimate = self._estimate(elapsed)
        if estimate + cost <= self.limit + _EPSILON:
            self._current += cost
            return Decision(now, True, 0.0, max(0.0, self.limit - estimate - cost))
        retry_after = self._retry_after(elapsed, cost)
        return Decision(now, False, retry_after, max(0.0, self.limit - estimate))

    def _advance(self, now: float) -> None:
        index = math.floor(now / self.window_s)
        if self._window_index is None or index > self._window_index + 1:
            self._previous = 0.0
            self._current = 0.0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0.0
        self._window_index = index

    def _estimate(self, elapsed: float) -> float:
        weight = max(0.0, 1.0 - elapsed / self.window_s)
        return self._previous * weight + self._current

    def _retry_after(self, elapsed: float, cost: float) -> float:
        # Within the current window the estimate only falls as the previous
        # window's weight decays; otherwise wait into the next window, where
        # the current count becomes the decaying previous count.
        headroom = self.limit - self._current - cost
        if headroom >= 0:
            wait_elapsed = self.window_s * (1.0 - headroom / self._previous)
            return max(0.0, wait_elapsed - elapsed)
        next_headroom = self.limit - cost
        next_elapsed = self.window_s * max(0.0, 1.0 - next_headroom / self._current)
        return (self.window_s - elapsed) + next_elapsed


def simulate(limiter: Limiter, timestamps: Sequence[float], cost: float = 1.0) -> SimulationResult:
    """Replay ``timestamps`` against ``limiter`` with ``cost`` per request.

    The whole trace is validated before any request is applied, so an invalid
    trace raises ``ValueError`` without mutating the limiter.  An invalid
    ``cost`` is rejected by the first request before it changes any state.
    """
    last = limiter.last_timestamp
    for timestamp in timestamps:
        last = _require_timestamp(timestamp, last)

    decisions = tuple(limiter.request(timestamp, cost) for timestamp in timestamps)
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
