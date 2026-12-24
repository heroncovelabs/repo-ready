"""Deterministic token-bucket and sliding-window-counter rate-limit simulators.

All time is supplied explicitly as float seconds; no wall-clock calls are made.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Deque, Iterable, List, Optional, Sequence

__all__ = [
    "Decision",
    "SimulationStats",
    "SimulationResult",
    "TokenBucket",
    "SlidingWindowCounter",
    "simulate",
]


def _positive(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return value


def _timestamp(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("timestamp must be finite")
    return value


@dataclass(frozen=True)
class Decision:
    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationStats:
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


@dataclass(frozen=True)
class SimulationResult:
    decisions: List[Decision]
    stats: SimulationStats


class TokenBucket:
    """Token bucket with continuous refill, starting full."""

    def __init__(self, capacity: float, refill_rate: float) -> None:
        self.capacity = _positive("capacity", capacity)
        self.refill_rate = _positive("refill_rate", refill_rate)
        self._tokens = self.capacity
        self._last: Optional[float] = None

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        now = _timestamp(timestamp)
        cost = _positive("cost", cost)
        if cost > self.capacity:
            raise ValueError("cost exceeds capacity")
        if self._last is not None:
            if now < self._last:
                raise ValueError("timestamps must be non-decreasing")
            self._tokens = min(
                self.capacity, self._tokens + (now - self._last) * self.refill_rate
            )
        self._last = now
        if self._tokens >= cost - 1e-12:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(now, True, 0.0, self._tokens)
        retry = (cost - self._tokens) / self.refill_rate
        return Decision(now, False, retry, self._tokens)


class SlidingWindowCounter:
    """Sliding-window log counter: at most ``limit`` cost units per ``window_s``."""

    def __init__(self, limit: int, window_s: float) -> None:
        self.limit = int(_positive("limit", limit))
        self.window_s = _positive("window_s", window_s)
        self._events: Deque[float] = deque()
        self._last: Optional[float] = None

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        now = _timestamp(timestamp)
        cost = _positive("cost", cost)
        if cost != int(cost):
            raise ValueError("cost must be an integer for a sliding window")
        n = int(cost)
        if n > self.limit:
            raise ValueError("cost exceeds limit")
        if self._last is not None and now < self._last:
            raise ValueError("timestamps must be non-decreasing")
        self._last = now
        while self._events and self._events[0] <= now - self.window_s:
            self._events.popleft()
        used = len(self._events)
        if used + n <= self.limit:
            self._events.extend([now] * n)
            return Decision(now, True, 0.0, float(self.limit - used - n))
        # Enough of the oldest events must expire so that used - k + n <= limit.
        k = used + n - self.limit
        expiry = self._events[k - 1] + self.window_s
        return Decision(now, False, max(0.0, expiry - now), float(self.limit - used))


def simulate(
    limiter,
    timestamps: Iterable[float],
    costs: Optional[Sequence[float]] = None,
) -> SimulationResult:
    """Run a request trace through ``limiter`` and aggregate the outcome."""
    times = list(timestamps)
    if costs is not None and len(costs) != len(times):
        raise ValueError("costs must match timestamps in length")
    prev: Optional[float] = None
    for t in times:
        t = _timestamp(t)
        if prev is not None and t < prev:
            raise ValueError("trace timestamps must be non-decreasing")
        prev = t
    decisions = [
        limiter.request(t, 1.0 if costs is None else costs[i])
        for i, t in enumerate(times)
    ]
    allowed = sum(1 for d in decisions if d.allowed)
    total = len(decisions)
    stats = SimulationStats(
        total=total,
        allowed=allowed,
        rejected=total - allowed,
        rejection_rate=(total - allowed) / total if total else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
    return SimulationResult(decisions, stats)
