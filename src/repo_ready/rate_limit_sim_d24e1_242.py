"""Deterministic rate-limit simulators for API quotas.

Two classic limiters are modelled, both driven purely by explicit float
timestamps (seconds) supplied by the caller, so results never depend on the
wall clock:

* :class:`TokenBucket` starts full with ``capacity`` tokens and refills
  continuously at ``rate_per_s`` tokens per second, so it absorbs bursts up
  to its capacity and then admits requests at the refill rate.
* :class:`SlidingWindowCounter` approximates a sliding window of
  ``window_s`` seconds by weighting the previous fixed window's count by the
  fraction of it still covered by the sliding window.

Each request yields a :class:`Decision` with the allow/deny outcome, how long
the caller must wait before the same request would be admitted
(``retry_after_s``) and the capacity remaining after the decision.
:func:`simulate` replays a trace of timestamps and aggregates rejection
statistics.  Invalid parameters and non-monotonic or non-finite timestamps
fail closed with ``ValueError``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

# Tolerance for float comparisons so that waiting exactly ``retry_after_s``
# is always enough to be admitted despite rounding in the refill arithmetic.
_EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request presented to a limiter."""

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions and aggregate rejection statistics of a trace."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    denied: int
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


class _Limiter:
    """Shared timestamp bookkeeping: time may never move backwards."""

    def __init__(self) -> None:
        self._last_ts: float | None = None

    @property
    def last_timestamp(self) -> float | None:
        return self._last_ts

    def _advance(self, timestamp: float) -> float:
        ts = _timestamp(timestamp)
        if self._last_ts is not None and ts < self._last_ts:
            raise ValueError("timestamps must be non-decreasing")
        self._last_ts = ts
        return ts


class TokenBucket(_Limiter):
    """Token bucket holding up to ``capacity`` tokens refilled at ``rate_per_s``."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        super().__init__()
        self.rate_per_s = _positive("rate_per_s", rate_per_s)
        self.capacity = _positive("capacity", capacity)
        self._tokens = self.capacity

    def allow(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Consume ``cost`` tokens at ``timestamp`` if available."""
        cost = _positive("cost", cost)
        if cost > self.capacity:
            raise ValueError("cost must not exceed capacity")
        previous = self._last_ts
        ts = self._advance(timestamp)
        if previous is not None:
            elapsed = ts - previous
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate_per_s)
        if self._tokens + _EPSILON >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(ts, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(ts, False, retry_after, self._tokens)


class SlidingWindowCounter(_Limiter):
    """Sliding-window counter admitting at most ``limit`` units per ``window_s``.

    Windows are aligned to multiples of ``window_s``.  The estimated usage at
    time ``t`` is ``previous * (1 - elapsed / window_s) + current`` where
    ``elapsed`` is the time since the current window started.
    """

    def __init__(self, limit: float, window_s: float) -> None:
        super().__init__()
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        self._window_index: int | None = None
        self._previous = 0.0
        self._current = 0.0

    def _roll(self, ts: float) -> None:
        index = math.floor(ts / self.window_s)
        if self._window_index is None or index - self._window_index > 1:
            self._previous = 0.0
            self._current = 0.0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0.0
        self._window_index = index

    def allow(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Count ``cost`` units at ``timestamp`` if the estimate stays within limit."""
        cost = _positive("cost", cost)
        if cost > self.limit:
            raise ValueError("cost must not exceed limit")
        ts = self._advance(timestamp)
        self._roll(ts)
        elapsed = ts - self._window_index * self.window_s
        weight = 1.0 - elapsed / self.window_s
        estimate = self._previous * weight + self._current
        if estimate + cost <= self.limit + _EPSILON:
            self._current += cost
            remaining = max(0.0, self.limit - estimate - cost)
            return Decision(ts, True, 0.0, remaining)
        remaining = max(0.0, self.limit - estimate)
        return Decision(ts, False, self._retry_after(elapsed, cost), remaining)

    def _retry_after(self, elapsed: float, cost: float) -> float:
        headroom = self.limit - self._current - cost
        if headroom >= 0:
            # Admitted later in this window once the previous window's
            # weighted contribution has decayed to at most ``headroom``.
            target = self.window_s * (1.0 - headroom / self._previous)
            return max(0.0, target - elapsed)
        # The current window alone is too full: wait for the next window, in
        # which today's count becomes the decaying previous count.
        target = self.window_s * (1.0 - (self.limit - cost) / self._current)
        return (self.window_s - elapsed) + max(0.0, target)


def simulate(
    limiter: TokenBucket | SlidingWindowCounter,
    timestamps: Iterable[float],
    cost: float = 1.0,
) -> SimulationResult:
    """Replay ``timestamps`` through ``limiter`` and aggregate the decisions.

    The whole trace is validated before any request is applied, so an invalid
    trace leaves the limiter untouched.
    """
    trace = [_timestamp(ts) for ts in timestamps]
    floor = limiter.last_timestamp
    for ts in trace:
        if floor is not None and ts < floor:
            raise ValueError("timestamps must be non-decreasing")
        floor = ts
    decisions = tuple(limiter.allow(ts, cost) for ts in trace)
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
