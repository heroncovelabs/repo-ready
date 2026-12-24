"""Deterministic token-bucket and sliding-window-counter rate-limit simulators.

All time comes from explicit float timestamps (seconds); no wall clock is used.
Invalid parameters or non-monotonic timestamps raise ``ValueError``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field


def _positive(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    v = float(value)
    if not math.isfinite(v) or v <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return v


def _timestamp(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    v = float(value)
    if not math.isfinite(v):
        raise ValueError("timestamp must be finite")
    return v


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
    decisions: list[Decision] = field(default_factory=list)
    stats: SimulationStats = field(
        default_factory=lambda: SimulationStats(0, 0, 0, 0.0, 0.0)
    )


class TokenBucket:
    """Token bucket starting full; refills ``rate`` tokens/second up to capacity."""

    def __init__(self, capacity: float, rate: float) -> None:
        self.capacity = _positive("capacity", capacity)
        self.rate = _positive("rate", rate)
        if self.capacity < 1:
            raise ValueError("capacity must be at least 1")
        self._tokens = self.capacity
        self._last: float | None = None

    def request(self, timestamp: float) -> Decision:
        t = _timestamp(timestamp)
        if self._last is not None:
            if t < self._last:
                raise ValueError("timestamps must be non-decreasing")
            self._tokens = min(
                self.capacity, self._tokens + (t - self._last) * self.rate
            )
        self._last = t
        if self._tokens >= 1.0:
            self._tokens -= 1.0
            return Decision(t, True, 0.0, self._tokens)
        return Decision(t, False, (1.0 - self._tokens) / self.rate, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter: fixed windows weighted by previous-window overlap."""

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        if self.limit < 1:
            raise ValueError("limit must be at least 1")
        self._index: int | None = None
        self._prev = 0
        self._cur = 0
        self._last: float | None = None

    def _roll(self, t: float) -> float:
        """Advance to t's window; return elapsed time within it."""
        idx = math.floor(t / self.window_s)
        if self._index is None:
            self._index = idx
        elif idx != self._index:
            self._prev = self._cur if idx == self._index + 1 else 0
            self._cur = 0
            self._index = idx
        return t - idx * self.window_s

    def request(self, timestamp: float) -> Decision:
        t = _timestamp(timestamp)
        if self._last is not None and t < self._last:
            raise ValueError("timestamps must be non-decreasing")
        self._last = t
        w = self.window_s
        elapsed = min(max(self._roll(t), 0.0), w)
        estimate = self._prev * (1.0 - elapsed / w) + self._cur
        if estimate + 1.0 <= self.limit:
            self._cur += 1
            return Decision(t, True, 0.0, self.limit - estimate - 1.0)
        return Decision(t, False, self._retry_after(elapsed), max(self.limit - estimate, 0.0))

    def _retry_after(self, elapsed: float) -> float:
        w = self.window_s
        room = self.limit - 1.0 - self._cur
        if room >= 0:
            if self._prev > 0:
                d = max(0.0, w * (1.0 - room / self._prev) - elapsed)
            else:
                d = 0.0
            if elapsed + d <= w:
                return d
        # Wait for the next window, where the current count becomes "previous".
        prev2 = self._cur
        room2 = self.limit - 1.0
        x = max(0.0, w * (1.0 - room2 / prev2)) if prev2 > 0 else 0.0
        return (w - elapsed) + x


def simulate(limiter: TokenBucket | SlidingWindowCounter, trace: Iterable[float]) -> SimulationResult:
    """Run a monotonic trace of timestamps through a limiter."""
    if not isinstance(limiter, (TokenBucket, SlidingWindowCounter)):
        raise ValueError("limiter must be a TokenBucket or SlidingWindowCounter")
    times = [_timestamp(t) for t in trace]
    for a, b in zip(times, times[1:]):
        if b < a:
            raise ValueError("trace timestamps must be non-decreasing")
    decisions = [limiter.request(t) for t in times]
    rejected = sum(1 for d in decisions if not d.allowed)
    total = len(decisions)
    stats = SimulationStats(
        total=total,
        allowed=total - rejected,
        rejected=rejected,
        rejection_rate=rejected / total if total else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
    return SimulationResult(decisions, stats)


def simulate_token_bucket(capacity: float, rate: float, trace: Iterable[float]) -> SimulationResult:
    return simulate(TokenBucket(capacity, rate), trace)


def simulate_sliding_window(limit: float, window_s: float, trace: Iterable[float]) -> SimulationResult:
    return simulate(SlidingWindowCounter(limit, window_s), trace)
