"""Deterministic rate-limit simulators for API quotas.

Two classic limiters are modelled, both driven purely by explicit float
timestamps (seconds) supplied by the caller, so simulations are reproducible
and never consult the wall clock:

* :class:`TokenBucket` refills ``rate_per_s`` tokens per second up to
  ``capacity`` and starts full, so bursts up to ``capacity`` are absorbed.
* :class:`SlidingWindowCounter` approximates a sliding window by weighting
  the previous fixed window's count by how much of it still overlaps the
  sliding window ending at the request time.  Windows are aligned to
  multiples of ``window_s``.

:func:`simulate` replays a trace of request timestamps against a limiter and
returns per-request decisions plus aggregate rejection statistics.

Invalid parameters and non-monotonic or non-finite timestamps fail closed
with ``ValueError``; denied requests never consume quota.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

# Tolerance absorbing float rounding so that, e.g., ten 0.1 s refills at
# 1 token/s yield a whole token and retrying at ``retry_after_s`` succeeds.
_EPS = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of one request: whether it was allowed and the quota left."""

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


class _Limiter:
    """Shared timestamp and cost validation for the limiters."""

    _max_cost: float

    def __init__(self) -> None:
        self._last_ts: float | None = None

    def _advance(self, timestamp: float, cost: float) -> tuple[float, float]:
        ts = _timestamp(timestamp)
        if self._last_ts is not None and ts < self._last_ts:
            raise ValueError("timestamps must be non-decreasing")
        cost = _positive("cost", cost)
        if cost > self._max_cost:
            raise ValueError("cost exceeds the limiter's maximum and can never be allowed")
        self._last_ts = ts
        return ts, cost

    def try_acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        raise NotImplementedError


class TokenBucket(_Limiter):
    """Token bucket holding up to ``capacity`` tokens, refilled continuously."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        super().__init__()
        self.rate_per_s = _positive("rate_per_s", rate_per_s)
        self.capacity = _positive("capacity", capacity)
        self._max_cost = self.capacity
        self._tokens = self.capacity

    def try_acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Spend ``cost`` tokens at ``timestamp`` if available."""
        previous = self._last_ts
        ts, cost = self._advance(timestamp, cost)
        if previous is not None:
            refill = (ts - previous) * self.rate_per_s
            self._tokens = min(self.capacity, self._tokens + refill)
        if self._tokens + _EPS >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(ts, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(ts, False, retry_after, self._tokens)


class SlidingWindowCounter(_Limiter):
    """Sliding-window counter allowing ``limit`` units per ``window_s`` seconds."""

    def __init__(self, limit: float, window_s: float) -> None:
        super().__init__()
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        self._max_cost = self.limit
        self._window_index: int | None = None
        self._previous = 0.0
        self._current = 0.0

    def _roll(self, ts: float) -> float:
        """Move to the window containing ``ts``; return the elapsed fraction."""
        index = math.floor(ts / self.window_s)
        if self._window_index is None or index - self._window_index > 1:
            self._previous = 0.0
            self._current = 0.0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0.0
        self._window_index = index
        return ts / self.window_s - index

    def try_acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Count ``cost`` units at ``timestamp`` if the window has room."""
        ts, cost = self._advance(timestamp, cost)
        elapsed = self._roll(ts)
        weighted = self._previous * (1.0 - elapsed) + self._current
        if weighted + cost <= self.limit + _EPS:
            self._current += cost
            return Decision(ts, True, 0.0, max(0.0, self.limit - weighted - cost))
        retry_after = self._retry_after(elapsed, cost)
        return Decision(ts, False, retry_after, max(0.0, self.limit - weighted))

    def _retry_after(self, elapsed: float, cost: float) -> float:
        """Seconds until ``cost`` more units fit, assuming no other traffic."""
        room = self.limit - self._current - cost
        if room >= 0:
            # Fits later in this window once enough of the previous one decays.
            target = 1.0 - room / self._previous
            return (target - elapsed) * self.window_s
        # Needs the next window, where the current count becomes the previous.
        target = 1.0 - (self.limit - cost) / self._current
        return (1.0 - elapsed + target) * self.window_s


def simulate(limiter: _Limiter, timestamps: Iterable[float]) -> SimulationResult:
    """Replay request ``timestamps`` (one unit each) against ``limiter``.

    The whole trace is validated before any request is applied, so a bad
    trace raises ``ValueError`` without mutating the limiter.
    """
    trace = [_timestamp(ts) for ts in timestamps]
    if any(later < earlier for earlier, later in zip(trace, trace[1:])):
        raise ValueError("timestamps must be non-decreasing")
    decisions = tuple(limiter.try_acquire(ts) for ts in trace)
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
