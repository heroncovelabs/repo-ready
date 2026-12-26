"""Deterministic token-bucket and sliding-window-counter rate-limit simulators.

Both limiters are driven purely by explicit float timestamps (seconds); no
wall-clock call is ever made, so identical traces give identical results.

* :class:`TokenBucket` refills ``rate`` tokens per second up to ``capacity``.
* :class:`SlidingWindowCounter` approximates a sliding window by weighting the
  previous fixed window's count by its remaining overlap with the sliding
  window.

``simulate`` runs a monotonic trace of timestamps through a limiter and
returns per-request :class:`Decision` objects plus aggregate
:class:`SimulationStats`.  Invalid parameters or non-monotonic traces raise
``ValueError`` (fail closed).  Only the standard library is used.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, List, Optional

__all__ = [
    "Decision",
    "SimulationResult",
    "SimulationStats",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate",
]


def _number(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return value


def _positive(name: str, value: float) -> float:
    value = _number(name, value)
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return value


@dataclass(frozen=True)
class Decision:
    """Outcome of one request."""

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationStats:
    """Aggregate counts for a simulated trace."""

    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


@dataclass(frozen=True)
class SimulationResult:
    decisions: List[Decision]
    stats: SimulationStats


class _Clocked:
    _last: Optional[float] = None

    def _advance(self, timestamp: float) -> float:
        ts = _number("timestamp", timestamp)
        if self._last is not None and ts < self._last:
            raise ValueError(
                f"timestamps must be non-decreasing: {ts!r} < {self._last!r}"
            )
        self._last = ts
        return ts


class TokenBucket(_Clocked):
    """Token bucket holding up to ``capacity`` tokens refilled at ``rate``/s."""

    def __init__(
        self, capacity: float, rate: float, initial_tokens: Optional[float] = None
    ) -> None:
        self.capacity = _positive("capacity", capacity)
        self.rate = _positive("rate", rate)
        if initial_tokens is None:
            tokens = self.capacity
        else:
            tokens = _number("initial_tokens", initial_tokens)
            if tokens < 0 or tokens > self.capacity:
                raise ValueError(
                    f"initial_tokens must be within [0, capacity], got {initial_tokens!r}"
                )
        self.tokens = tokens

    def allow(self, timestamp: float, cost: float = 1.0) -> Decision:
        cost = _positive("cost", cost)
        if cost > self.capacity:
            raise ValueError(f"cost {cost!r} exceeds capacity {self.capacity!r}")
        previous = self._last
        ts = self._advance(timestamp)
        if previous is not None:
            self.tokens = min(self.capacity, self.tokens + (ts - previous) * self.rate)
        if self.tokens >= cost:
            self.tokens -= cost
            return Decision(ts, True, 0.0, self.tokens)
        return Decision(ts, False, (cost - self.tokens) / self.rate, self.tokens)


class SlidingWindowCounter(_Clocked):
    """Sliding-window-counter limiter allowing ``limit`` requests per ``window_s``."""

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        self._index: Optional[int] = None
        self._current = 0.0
        self._previous = 0.0

    def _roll(self, ts: float) -> None:
        index = math.floor(ts / self.window_s)
        if self._index is None:
            self._index = index
        elif index != self._index:
            self._previous = self._current if index == self._index + 1 else 0.0
            self._current = 0.0
            self._index = index

    def _estimate(self, ts: float) -> float:
        elapsed = ts - self._index * self.window_s
        weight = max(0.0, 1.0 - elapsed / self.window_s)
        return self._previous * weight + self._current

    def allow(self, timestamp: float, cost: float = 1.0) -> Decision:
        cost = _positive("cost", cost)
        if cost > self.limit:
            raise ValueError(f"cost {cost!r} exceeds limit {self.limit!r}")
        ts = self._advance(timestamp)
        self._roll(ts)
        used = self._estimate(ts)
        if used + cost <= self.limit:
            self._current += cost
            return Decision(ts, True, 0.0, self.limit - used - cost)
        return Decision(
            ts, False, self._retry_after(ts, cost), max(0.0, self.limit - used)
        )

    def _retry_after(self, ts: float, cost: float) -> float:
        """Delay until ``cost`` fits, assuming no other requests arrive."""
        start = self._index * self.window_s
        end = start + self.window_s
        # Inside this window only the previous window's weight decays.
        room = self.limit - cost - self._current
        if self._previous > 0 and room >= 0:
            t = start + self.window_s * (1.0 - room / self._previous)
            if t <= end:
                return max(0.0, t - ts)
        # Otherwise wait for the next window, where current becomes previous.
        room = self.limit - cost
        if self._current <= 0 or room >= self._current:
            return max(0.0, end - ts)
        t = end + self.window_s * (1.0 - room / self._current)
        return max(0.0, t - ts)


def simulate(limiter, trace: Iterable[float], cost: float = 1.0) -> SimulationResult:
    """Run a monotonic trace of request timestamps through ``limiter``."""
    times = [_number("timestamp", t) for t in trace]
    for earlier, later in zip(times, times[1:]):
        if later < earlier:
            raise ValueError("trace timestamps must be non-decreasing")
    decisions = [limiter.allow(t, cost) for t in times]
    total = len(decisions)
    allowed = sum(1 for d in decisions if d.allowed)
    rejected = total - allowed
    stats = SimulationStats(
        total=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / total if total else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
    return SimulationResult(decisions, stats)
