"""Deterministic token-bucket and sliding-window-counter rate-limit simulators.

All limiters are driven by explicit float timestamps (seconds); no wall-clock
calls are made. Invalid parameters or non-monotonic input raise ValueError.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Union

_EPS = 1e-9


def _positive(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return float(value)


def _timestamp(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return float(value)


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request."""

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
    """Token bucket: `capacity` tokens, refilled at `rate` tokens/second."""

    def __init__(self, rate: float, capacity: float, start: float = 0.0) -> None:
        self.rate = _positive("rate", rate)
        self.capacity = _positive("capacity", capacity)
        self._last = _timestamp("start", start)
        self._tokens = self.capacity

    def _refill(self, now: float) -> None:
        now = _timestamp("now", now)
        if now < self._last:
            raise ValueError("timestamps must be non-decreasing")
        self._tokens = min(self.capacity, self._tokens + (now - self._last) * self.rate)
        self._last = now

    def tokens(self, now: float) -> float:
        self._refill(now)
        return self._tokens

    def request(self, now: float, cost: float = 1.0) -> Decision:
        cost = _positive("cost", cost)
        if cost > self.capacity + _EPS:
            raise ValueError("cost exceeds capacity")
        self._refill(now)
        if self._tokens + _EPS >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(self._last, True, 0.0, self._tokens)
        retry = (cost - self._tokens) / self.rate
        return Decision(self._last, False, retry, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter: at most `limit` requests per `window_s`.

    Uses two fixed windows and weights the previous one by its remaining
    overlap with the sliding window.
    """

    def __init__(self, limit: float, window_s: float, start: float = 0.0) -> None:
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        self._last = _timestamp("start", start)
        self._index = math.floor(self._last / self.window_s)
        self._current = 0.0
        self._previous = 0.0

    def _advance(self, now: float) -> None:
        now = _timestamp("now", now)
        if now < self._last:
            raise ValueError("timestamps must be non-decreasing")
        index = math.floor(now / self.window_s)
        if index > self._index:
            self._previous = self._current if index == self._index + 1 else 0.0
            self._current = 0.0
            self._index = index
        self._last = now

    def _weight(self, now: float) -> float:
        elapsed = (now - self._index * self.window_s) / self.window_s
        return min(1.0, max(0.0, 1.0 - elapsed))

    def _estimate(self, now: float) -> float:
        return self._previous * self._weight(now) + self._current

    def remaining(self, now: float) -> float:
        self._advance(now)
        return max(0.0, self.limit - self._estimate(now))

    def request(self, now: float, cost: float = 1.0) -> Decision:
        cost = _positive("cost", cost)
        if cost > self.limit + _EPS:
            raise ValueError("cost exceeds limit")
        self._advance(now)
        now = float(now)
        est = self._estimate(now)
        if est + cost <= self.limit + _EPS:
            self._current += cost
            return Decision(now, True, 0.0, max(0.0, self.limit - est - cost))
        return Decision(now, False, self._retry_after(now, cost), max(0.0, self.limit - est))

    def _retry_after(self, now: float, cost: float) -> float:
        end = (self._index + 1) * self.window_s
        need = self._estimate(now) + cost - self.limit
        if self._previous > 0:
            t = need / (self._previous / self.window_s)
            if now + t <= end + _EPS:
                return max(0.0, t)
        # Wait for the next window, where the current count becomes "previous"
        # and decays linearly; need base * (1 - u/window) <= limit - cost.
        base = self._current
        wait = max(0.0, end - now)
        target = self.limit - cost
        if base <= 0 or target >= base:
            return wait
        return wait + self.window_s * (1.0 - target / base)


Limiter = Union[TokenBucket, SlidingWindowCounter]


def simulate(limiter: Limiter, trace: Iterable[Union[float, Sequence[float]]]) -> SimulationResult:
    """Run a trace of timestamps (or (timestamp, cost) pairs) through a limiter.

    Timestamps must be non-decreasing; otherwise ValueError is raised.
    """
    decisions: List[Decision] = []
    prev: Optional[float] = None
    for item in trace:
        if isinstance(item, (tuple, list)):
            if len(item) != 2:
                raise ValueError("trace entries must be timestamp or (timestamp, cost)")
            ts, cost = item
        else:
            ts, cost = item, 1.0
        ts = _timestamp("timestamp", ts)
        if prev is not None and ts < prev:
            raise ValueError("trace timestamps must be non-decreasing")
        prev = ts
        decisions.append(limiter.request(ts, cost))
    total = len(decisions)
    allowed = sum(1 for d in decisions if d.allowed)
    rejected = total - allowed
    stats = SimulationStats(
        total=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=(rejected / total) if total else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
    return SimulationResult(decisions, stats)
