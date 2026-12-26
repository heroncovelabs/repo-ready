"""Deterministic token-bucket and sliding-window-counter rate-limit simulators.

All time is supplied explicitly as float seconds; no wall-clock calls are made.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Union

_EPS = 1e-9


def _num(name: str, value: object, *, positive: bool = True) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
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


@dataclass
class SimulationStats:
    total: int = 0
    allowed: int = 0
    rejected: int = 0
    rejection_rate: float = 0.0
    max_retry_after_s: float = 0.0


@dataclass
class SimulationResult:
    decisions: List[Decision] = field(default_factory=list)
    stats: SimulationStats = field(default_factory=SimulationStats)


class _Base:
    _last: Optional[float] = None

    def _check_time(self, ts: object) -> float:
        t = _num("timestamp", ts, positive=False)
        if self._last is not None and t < self._last:
            raise ValueError("timestamps must be monotonic non-decreasing")
        return t


class TokenBucket(_Base):
    """Token bucket: refills at rate_per_s up to capacity; starts full."""

    def __init__(self, rate_per_s: float, capacity: float,
                 initial_tokens: Optional[float] = None) -> None:
        self.rate = _num("rate_per_s", rate_per_s)
        self.capacity = _num("capacity", capacity)
        if initial_tokens is None:
            self.tokens = self.capacity
        else:
            self.tokens = _num("initial_tokens", initial_tokens, positive=False)
            if self.tokens < 0 or self.tokens > self.capacity:
                raise ValueError("initial_tokens must be within [0, capacity]")
        self._last = None

    def request(self, ts: float, cost: float = 1.0) -> Decision:
        t = self._check_time(ts)
        c = _num("cost", cost)
        if c > self.capacity:
            raise ValueError("cost exceeds capacity")
        if self._last is not None:
            self.tokens = min(self.capacity,
                              self.tokens + (t - self._last) * self.rate)
        self._last = t
        if self.tokens + _EPS >= c:
            self.tokens = max(0.0, self.tokens - c)
            return Decision(t, True, 0.0, self.tokens)
        return Decision(t, False, (c - self.tokens) / self.rate, self.tokens)


class SlidingWindowCounter(_Base):
    """Sliding window counter: previous fixed window weighted by overlap."""

    def __init__(self, limit: int, window_s: float) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError("limit must be an integer")
        if limit <= 0:
            raise ValueError("limit must be positive")
        self.limit = limit
        self.window = _num("window_s", window_s)
        self._start = 0.0
        self._prev = 0
        self._cur = 0
        self._last = None

    def _roll(self, t: float) -> None:
        start = math.floor(t / self.window) * self.window
        if self._last is None:
            self._start, self._prev, self._cur = start, 0, 0
            return
        if start <= self._start:
            return
        steps = round((start - self._start) / self.window)
        self._prev = self._cur if steps == 1 else 0
        self._cur = 0
        self._start = start

    def _estimate(self, t: float) -> float:
        frac = min(1.0, max(0.0, (t - self._start) / self.window))
        return self._prev * (1.0 - frac) + self._cur

    def _retry_after(self, t: float, cost: int) -> float:
        start, prev, cur = self._start, self._prev, self._cur
        while True:
            room = self.limit - cur - cost
            if room >= 0 and prev == 0:
                return max(0.0, start - t)
            if room > 0:
                f = 1.0 - room / prev
                if f < 1.0:
                    return max(0.0, start + f * self.window - t)
            start += self.window
            prev, cur = cur, 0

    def request(self, ts: float, cost: int = 1) -> Decision:
        t = self._check_time(ts)
        if isinstance(cost, bool) or not isinstance(cost, int) or cost <= 0:
            raise ValueError("cost must be a positive integer")
        if cost > self.limit:
            raise ValueError("cost exceeds limit")
        self._roll(t)
        self._last = t
        est = self._estimate(t)
        if est + cost <= self.limit + _EPS:
            self._cur += cost
            return Decision(t, True, 0.0,
                            max(0.0, self.limit - self._estimate(t)))
        return Decision(t, False, self._retry_after(t, cost),
                        max(0.0, self.limit - est))


def simulate(limiter: Union[TokenBucket, SlidingWindowCounter],
             timestamps: Sequence[float]) -> SimulationResult:
    """Run a request trace (one request per timestamp) through a limiter."""
    if not isinstance(limiter, (TokenBucket, SlidingWindowCounter)):
        raise ValueError("limiter must be a TokenBucket or SlidingWindowCounter")
    prev: Optional[float] = None
    times = []
    for ts in timestamps:
        t = _num("timestamp", ts, positive=False)
        if prev is not None and t < prev:
            raise ValueError("timestamps must be monotonic non-decreasing")
        prev = t
        times.append(t)
    result = SimulationResult()
    for t in times:
        result.decisions.append(limiter.request(t))
    s = result.stats
    s.total = len(result.decisions)
    s.allowed = sum(1 for d in result.decisions if d.allowed)
    s.rejected = s.total - s.allowed
    s.rejection_rate = s.rejected / s.total if s.total else 0.0
    s.max_retry_after_s = max((d.retry_after_s for d in result.decisions),
                              default=0.0)
    return result
