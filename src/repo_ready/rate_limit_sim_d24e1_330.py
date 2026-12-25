"""Deterministic token-bucket and sliding-window-counter rate-limit simulators.

Both limiters are driven purely by explicit float timestamps (seconds) supplied
by the caller; nothing here reads a clock, so a trace always produces the same
decisions.  Timestamps must be finite and non-decreasing; equal timestamps model
a burst of simultaneous requests.

* :class:`TokenBucket` holds up to ``capacity`` tokens and refills continuously
  at ``refill_rate_per_s``.  It starts full, so a burst of ``capacity`` requests
  is absorbed immediately.
* :class:`SlidingWindowCounter` allows ``limit`` requests per ``window_s``.  It
  keeps counts for the current and previous fixed windows (aligned to multiples
  of ``window_s`` from 0.0) and weights the previous count by how much of it
  still overlaps the sliding window.

Every decision reports whether the request was allowed, how long the caller
must wait before an identical request would be allowed (``retry_after_s``,
``0.0`` when allowed), and the remaining quota after the decision.
:func:`simulate` replays a whole trace and adds aggregate rejection stats.

Invalid parameters and out-of-order timestamps raise ``ValueError`` without
changing limiter state.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Union

# Tolerance for float comparisons so a request retried exactly after
# ``retry_after_s`` is not denied by rounding error.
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
    """Per-request decisions plus aggregate rejection stats for a trace."""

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


def _check_cost(cost: float, maximum: float) -> float:
    cost = _positive("cost", cost)
    if cost > maximum:
        raise ValueError("cost exceeds limiter capacity and can never be allowed")
    return cost


class TokenBucket:
    """Token bucket that starts full and refills continuously."""

    def __init__(self, capacity: float, refill_rate_per_s: float) -> None:
        self.capacity = _positive("capacity", capacity)
        self.refill_rate_per_s = _positive("refill_rate_per_s", refill_rate_per_s)
        self._tokens = self.capacity
        self._last: float | None = None

    def allow(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Decide whether a request of ``cost`` tokens at ``timestamp`` passes."""
        now = _timestamp(timestamp)
        cost = _check_cost(cost, self.capacity)
        if self._last is not None and now < self._last:
            raise ValueError("timestamps must be non-decreasing")

        tokens = self._tokens
        if self._last is not None:
            tokens = min(self.capacity, tokens + (now - self._last) * self.refill_rate_per_s)
        self._last = now

        if tokens + _EPSILON >= cost:
            self._tokens = max(0.0, tokens - cost)
            return Decision(now, True, 0.0, self._tokens)
        self._tokens = tokens
        retry_after = (cost - tokens) / self.refill_rate_per_s
        return Decision(now, False, retry_after, tokens)


class SlidingWindowCounter:
    """Sliding-window counter approximating a rolling ``limit`` per ``window_s``."""

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        self._window_index: int | None = None
        self._current = 0.0
        self._previous = 0.0
        self._last: float | None = None

    def _advance(self, now: float) -> None:
        index = math.floor(now / self.window_s)
        if self._window_index is None or index - self._window_index > 1:
            self._previous = 0.0
            self._current = 0.0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0.0
        self._window_index = index

    def allow(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Decide whether a request of ``cost`` units at ``timestamp`` passes."""
        now = _timestamp(timestamp)
        cost = _check_cost(cost, self.limit)
        if self._last is not None and now < self._last:
            raise ValueError("timestamps must be non-decreasing")
        self._last = now
        self._advance(now)

        window = self.window_s
        elapsed = now - self._window_index * window
        estimate = self._previous * (window - elapsed) / window + self._current

        if estimate + cost <= self.limit + _EPSILON:
            self._current += cost
            remaining = max(0.0, self.limit - estimate - cost)
            return Decision(now, True, 0.0, remaining)
        retry_after = self._retry_after(elapsed, cost)
        return Decision(now, False, retry_after, max(0.0, self.limit - estimate))

    def _retry_after(self, elapsed: float, cost: float) -> float:
        """Seconds until ``cost`` fits, assuming no further requests arrive."""
        window = self.window_s
        if self._current + cost <= self.limit:
            # The previous window's weight decays enough within this window.
            target = window - (self.limit - self._current - cost) * window / self._previous
            return max(0.0, target - elapsed)
        # Wait for the next window, where the current count becomes the previous.
        target = max(0.0, window - (self.limit - cost) * window / self._current)
        return (window - elapsed) + target


Limiter = Union[TokenBucket, SlidingWindowCounter]


def simulate(limiter: Limiter, timestamps: Iterable[float], cost: float = 1.0) -> SimulationResult:
    """Replay ``timestamps`` through ``limiter`` and collect decisions and stats.

    The whole trace is validated before any request is applied, so an invalid
    trace raises ``ValueError`` and leaves ``limiter`` untouched.
    """
    trace = [_timestamp(value) for value in timestamps]
    for earlier, later in zip(trace, trace[1:]):
        if later < earlier:
            raise ValueError("trace timestamps must be non-decreasing")

    decisions = tuple(limiter.allow(now, cost) for now in trace)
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
