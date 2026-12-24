"""Deterministic token-bucket and sliding-window-counter rate-limit simulators.

All time is supplied explicitly as float seconds; no wall-clock calls are made.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Union

_EPS = 1e-9


def _finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    v = float(value)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite")
    return v


def _positive(value: object, name: str) -> float:
    v = _finite(value, name)
    if v <= 0:
        raise ValueError(f"{name} must be positive")
    return v


@dataclass(frozen=True)
class Decision:
    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


class TokenBucket:
    """Token bucket refilled continuously at ``rate_per_s`` up to ``capacity``."""

    def __init__(self, rate_per_s: float, capacity: float, initial_tokens: Optional[float] = None) -> None:
        self.rate_per_s = _positive(rate_per_s, "rate_per_s")
        self.capacity = _positive(capacity, "capacity")
        if initial_tokens is None:
            self._tokens = self.capacity
        else:
            t = _finite(initial_tokens, "initial_tokens")
            if t < 0 or t > self.capacity:
                raise ValueError("initial_tokens must be within [0, capacity]")
            self._tokens = t
        self._last: Optional[float] = None

    def allow(self, timestamp: float, cost: float = 1.0) -> Decision:
        ts = _finite(timestamp, "timestamp")
        cost = _positive(cost, "cost")
        if cost > self.capacity:
            raise ValueError("cost must not exceed capacity")
        if self._last is not None:
            if ts < self._last:
                raise ValueError("timestamps must be non-decreasing")
            self._tokens = min(self.capacity, self._tokens + (ts - self._last) * self.rate_per_s)
        self._last = ts
        if self._tokens + _EPS >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(ts, True, 0.0, self._tokens)
        retry = (cost - self._tokens) / self.rate_per_s
        return Decision(ts, False, retry, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter: weighted previous fixed window plus current window."""

    def __init__(self, limit: int, window_s: float) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError("limit must be an integer")
        if limit <= 0:
            raise ValueError("limit must be positive")
        self.limit = limit
        self.window_s = _positive(window_s, "window_s")
        self._index: Optional[int] = None
        self._curr = 0
        self._prev = 0
        self._last: Optional[float] = None

    def _roll(self, ts: float) -> float:
        idx = math.floor(ts / self.window_s)
        if self._index is None:
            self._index = idx
        elif idx != self._index:
            self._prev = self._curr if idx == self._index + 1 else 0
            self._curr = 0
            self._index = idx
        return ts - idx * self.window_s

    def _estimate(self, elapsed: float) -> float:
        return self._prev * (1.0 - elapsed / self.window_s) + self._curr

    def allow(self, timestamp: float) -> Decision:
        ts = _finite(timestamp, "timestamp")
        if self._last is not None and ts < self._last:
            raise ValueError("timestamps must be non-decreasing")
        self._last = ts
        elapsed = self._roll(ts)
        est = self._estimate(elapsed)
        if est + 1.0 <= self.limit + _EPS:
            self._curr += 1
            return Decision(ts, True, 0.0, max(0.0, self.limit - est - 1.0))
        retry = self._retry_after(elapsed)
        return Decision(ts, False, retry, max(0.0, self.limit - est))

    def _retry_after(self, elapsed: float) -> float:
        w = self.window_s
        room = self.limit - self._curr - 1
        if self._prev > 0 and room >= 0:
            need = w * (1.0 - room / self._prev)
            if need < w:
                return max(0.0, need - elapsed)
        # Wait for the next window, where the current count becomes the previous.
        room = self.limit - 1
        need = w * (1.0 - room / self._curr) if self._curr > 0 else 0.0
        return max(0.0, w - elapsed + max(0.0, need))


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


def simulate(limiter: Union[TokenBucket, SlidingWindowCounter], timestamps: Iterable[float]) -> SimulationResult:
    """Run a trace of request timestamps (non-decreasing) through ``limiter``."""
    if not isinstance(limiter, (TokenBucket, SlidingWindowCounter)):
        raise ValueError("limiter must be a TokenBucket or SlidingWindowCounter")
    trace: Sequence[float] = [_finite(t, "timestamp") for t in timestamps]
    for a, b in zip(trace, trace[1:]):
        if b < a:
            raise ValueError("timestamps must be non-decreasing")
    decisions = [limiter.allow(t) for t in trace]
    allowed = sum(1 for d in decisions if d.allowed)
    total = len(decisions)
    rejected = total - allowed
    stats = SimulationStats(
        total=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=(rejected / total) if total else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
    return SimulationResult(decisions, stats)
