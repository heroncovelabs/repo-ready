"""Deterministic rate-limit simulators for API quotas.

Two classic limiters are modelled, both driven purely by explicit float
timestamps (seconds) supplied by the caller, so results never depend on the
wall clock:

* :class:`TokenBucket` starts full with ``capacity`` tokens and refills
  continuously at ``rate_per_s``; each request spends one token.
* :class:`SlidingWindowCounter` keeps per-window counts for fixed windows of
  ``window_s`` seconds aligned at ``t = 0`` and estimates the rolling count as
  ``previous * (1 - elapsed / window_s) + current``.

:func:`simulate` replays a (possibly bursty) trace of request timestamps
through a limiter and returns per-request decisions plus aggregate rejection
statistics.  Invalid parameters and non-monotonic traces fail closed with
``ValueError`` before any decision is made.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

# Tolerance absorbing float rounding so that, e.g., ten refills of 0.1 tokens
# count as one whole token and retrying exactly at ``retry_after_s`` succeeds.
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
    """Per-request decisions and aggregate rejection statistics for a trace."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


def _positive_number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return float(value)


def _timestamp(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    if not math.isfinite(value):
        raise ValueError("timestamp must be finite")
    return float(value)


class TokenBucket:
    """Token bucket holding up to ``capacity`` tokens refilled at ``rate_per_s``."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _positive_number("rate_per_s", rate_per_s)
        self.capacity = _positive_number("capacity", capacity)
        if self.capacity < 1:
            raise ValueError("capacity must be at least 1 token")
        self._tokens = self.capacity
        self._last: float | None = None

    def request(self, timestamp: float) -> Decision:
        """Try to spend one token at ``timestamp`` (non-decreasing seconds)."""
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
    """Sliding-window counter allowing about ``limit`` requests per ``window_s``."""

    def __init__(self, limit: int, window_s: float) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer")
        self.limit = limit
        self.window_s = _positive_number("window_s", window_s)
        self._index: int | None = None
        self._last: float | None = None
        self._previous = 0
        self._current = 0

    def request(self, timestamp: float) -> Decision:
        """Try to admit one request at ``timestamp`` (non-decreasing seconds)."""
        now = _timestamp(timestamp)
        if self._last is not None and now < self._last:
            raise ValueError("timestamps must be non-decreasing")
        self._last = now

        index = math.floor(now / self.window_s)
        if self._index is None or index - self._index > 1:
            self._previous, self._current = 0, 0
        elif index - self._index == 1:
            self._previous, self._current = self._current, 0
        self._index = index

        elapsed = now - index * self.window_s
        estimate = self._estimate(elapsed)
        if estimate + 1 <= self.limit + _EPSILON:
            self._current += 1
            return Decision(now, True, 0.0, max(0.0, self.limit - estimate - 1))
        return Decision(now, False, self._retry_after(elapsed), max(0.0, self.limit - estimate))

    def _estimate(self, elapsed: float) -> float:
        weight = 1 - elapsed / self.window_s
        return self._previous * weight + self._current

    def _retry_after(self, elapsed: float) -> float:
        """Seconds until the estimate leaves room for one more request."""
        room = self.limit - self._current - 1
        if room >= 0:
            # The previous window's weight decays enough within this window.
            target = self.window_s * (1 - room / self._previous)
            return max(0.0, target - elapsed)
        # Wait for the next window, where the current count becomes the
        # decaying previous count and must fall to ``limit - 1``.
        target = self.window_s * (1 - (self.limit - 1) / self._current)
        return (self.window_s - elapsed) + max(0.0, target)


def simulate(limiter: TokenBucket | SlidingWindowCounter, timestamps: Sequence[float]) -> SimulationResult:
    """Replay ``timestamps`` through ``limiter`` and summarise the decisions.

    The whole trace is validated (finite, non-decreasing) before the limiter
    is touched, so an invalid trace raises ``ValueError`` without side effects.
    """
    trace = [_timestamp(t) for t in timestamps]
    for earlier, later in zip(trace, trace[1:]):
        if later < earlier:
            raise ValueError("timestamps must be non-decreasing")

    decisions = tuple(limiter.request(t) for t in trace)
    allowed = sum(1 for d in decisions if d.allowed)
    rejected = len(decisions) - allowed
    return SimulationResult(
        decisions=decisions,
        total=len(decisions),
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / len(decisions) if decisions else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
