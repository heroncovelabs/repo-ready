"""Deterministic token-bucket and sliding-window-counter rate-limit simulators.

All limiters are driven by explicit float timestamps (seconds); no wall-clock
calls are made. Invalid parameters or non-monotonic timestamps raise ValueError.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence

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
    decisions: tuple[Decision, ...]
    stats: SimulationStats


class _Limiter:
    def __init__(self) -> None:
        self._last: float | None = None

    def _advance(self, now: float) -> float:
        now = _timestamp("timestamp", now)
        if self._last is not None and now < self._last:
            raise ValueError("timestamps must be non-decreasing")
        self._last = now
        return now

    def request(self, now: float, cost: float = 1.0) -> Decision:
        raise NotImplementedError


class TokenBucket(_Limiter):
    """Token bucket with continuous refill; starts full."""

    def __init__(self, capacity: float, refill_rate: float) -> None:
        super().__init__()
        self.capacity = _positive("capacity", capacity)
        self.refill_rate = _positive("refill_rate", refill_rate)
        self._tokens = self.capacity

    def request(self, now: float, cost: float = 1.0) -> Decision:
        cost = _positive("cost", cost)
        if cost > self.capacity + _EPS:
            raise ValueError("cost exceeds capacity")
        prev = self._last
        now = self._advance(now)
        if prev is not None:
            self._tokens = min(
                self.capacity, self._tokens + (now - prev) * self.refill_rate
            )
        if self._tokens + _EPS >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(now, True, 0.0, self._tokens)
        retry = (cost - self._tokens) / self.refill_rate
        return Decision(now, False, retry, self._tokens)


class SlidingWindowCounter(_Limiter):
    """Sliding-window counter: weighted blend of previous and current fixed windows."""

    def __init__(self, limit: int, window_s: float) -> None:
        super().__init__()
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer")
        self.limit = limit
        self.window_s = _positive("window_s", window_s)
        self._index: int | None = None
        self._cur = 0
        self._prev = 0

    def _roll(self, now: float) -> None:
        idx = math.floor(now / self.window_s)
        if self._index is None:
            self._index = idx
        elif idx != self._index:
            self._prev = self._cur if idx == self._index + 1 else 0
            self._cur = 0
            self._index = idx

    def _estimate(self, now: float) -> float:
        assert self._index is not None
        frac = (now - self._index * self.window_s) / self.window_s
        frac = min(max(frac, 0.0), 1.0)
        return self._prev * (1.0 - frac) + self._cur

    def request(self, now: float, cost: float = 1.0) -> Decision:
        if cost != 1.0:
            raise ValueError("sliding window counter only supports cost=1")
        now = self._advance(now)
        self._roll(now)
        est = self._estimate(now)
        if est + 1.0 <= self.limit + _EPS:
            self._cur += 1
            return Decision(now, True, 0.0, max(0.0, self.limit - est - 1.0))
        return Decision(
            now, False, self._retry_after(now, est), max(0.0, self.limit - est)
        )

    def _retry_after(self, now: float, est: float) -> float:
        """Earliest delay at which a request would be admitted (no new arrivals)."""
        assert self._index is not None
        end = (self._index + 1) * self.window_s
        if self._prev > 0:
            need = est + 1.0 - self.limit
            t = need / (self._prev / self.window_s)
            if now + t <= end + _EPS:
                return max(0.0, t)
        # Next window: prev = cur, cur = 0; estimate = cur * (1 - frac).
        wait = max(0.0, end - now)
        need = self._cur + 1.0 - self.limit
        if need <= 0 or self._cur == 0:
            return wait
        return wait + need / (self._cur / self.window_s)


def simulate(limiter: _Limiter, trace: Iterable[float]) -> SimulationResult:
    """Run a trace of timestamps (non-decreasing) through ``limiter``."""
    times: Sequence[float] = [_timestamp("timestamp", t) for t in trace]
    for a, b in zip(times, times[1:]):
        if b < a:
            raise ValueError("trace timestamps must be non-decreasing")
    decisions = tuple(limiter.request(t) for t in times)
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


def simulate_token_bucket(
    capacity: float, refill_rate: float, trace: Iterable[float]
) -> SimulationResult:
    return simulate(TokenBucket(capacity, refill_rate), trace)


def simulate_sliding_window(
    limit: int, window_s: float, trace: Iterable[float]
) -> SimulationResult:
    return simulate(SlidingWindowCounter(limit, window_s), trace)
