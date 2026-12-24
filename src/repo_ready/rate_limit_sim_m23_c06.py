"""Deterministic token-bucket and sliding-window-counter rate-limit simulators.

All time is passed explicitly as float seconds; no wall-clock is used.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, List, Optional, Union


def _num(value: object, name: str, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number")
    v = float(value)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite")
    if positive and v <= 0:
        raise ValueError(f"{name} must be positive")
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
    decisions: List[Decision]
    stats: SimulationStats


class TokenBucket:
    """Token bucket starting full; refills at ``rate`` tokens/second."""

    def __init__(self, rate: float, capacity: float) -> None:
        self.rate = _num(rate, "rate", True)
        self.capacity = _num(capacity, "capacity", True)
        self._tokens = self.capacity
        self._last: Optional[float] = None

    def request(self, t: float, cost: float = 1.0) -> Decision:
        t = _num(t, "timestamp")
        cost = _num(cost, "cost", True)
        if cost > self.capacity:
            raise ValueError("cost exceeds capacity")
        if self._last is not None:
            if t < self._last:
                raise ValueError("timestamps must be non-decreasing")
            self._tokens = min(
                self.capacity, self._tokens + (t - self._last) * self.rate
            )
        self._last = t
        # tolerate float rounding error in refill arithmetic
        if self._tokens + 1e-9 >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(t, True, 0.0, self._tokens)
        retry = (cost - self._tokens) / self.rate
        return Decision(t, False, retry, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter: weighted previous fixed window + current one."""

    def __init__(self, limit: int, window_s: float) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError("limit must be an integer")
        if limit <= 0:
            raise ValueError("limit must be positive")
        self.limit = limit
        self.window_s = _num(window_s, "window_s", True)
        self._start = 0.0
        self._prev = 0
        self._cur = 0
        self._last: Optional[float] = None

    def _roll(self, t: float) -> None:
        idx = math.floor(t / self.window_s)
        cur_idx = math.floor(self._start / self.window_s)
        if idx == cur_idx:
            return
        if idx == cur_idx + 1:
            self._prev = self._cur
        else:
            self._prev = 0
        self._cur = 0
        self._start = idx * self.window_s

    def _estimate(self, t: float) -> float:
        frac = min(1.0, max(0.0, (t - self._start) / self.window_s))
        return self._prev * (1.0 - frac) + self._cur

    def request(self, t: float) -> Decision:
        t = _num(t, "timestamp")
        if self._last is not None and t < self._last:
            raise ValueError("timestamps must be non-decreasing")
        self._last = t
        self._roll(t)
        est = self._estimate(t)
        if est + 1.0 <= self.limit + 1e-9:
            self._cur += 1
            return Decision(t, True, 0.0, max(0.0, self.limit - self._estimate(t)))
        return Decision(t, False, self._retry_after(t), max(0.0, self.limit - est))

    def _retry_after(self, t: float) -> float:
        w = self.window_s
        if self._prev > 0:
            need = 1.0 - (self.limit - self._cur - 1) / self._prev
            if need < 1.0:
                return max(0.0, self._start + max(0.0, need) * w - t)
        # next window: previous count becomes self._cur, current is empty
        if self._cur > 0:
            need = max(0.0, 1.0 - (self.limit - 1) / self._cur)
        else:
            need = 0.0
        return max(0.0, self._start + w + need * w - t)


def simulate(
    limiter: Union[TokenBucket, SlidingWindowCounter], trace: Iterable[float]
) -> SimulationResult:
    """Run a trace of request timestamps through a limiter."""
    if not isinstance(limiter, (TokenBucket, SlidingWindowCounter)):
        raise ValueError("unsupported limiter")
    times = [_num(t, "timestamp") for t in trace]
    for a, b in zip(times, times[1:]):
        if b < a:
            raise ValueError("trace timestamps must be non-decreasing")
    decisions = [limiter.request(t) for t in times]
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
