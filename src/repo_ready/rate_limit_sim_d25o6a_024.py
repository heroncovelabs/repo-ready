"""Deterministic token-bucket and sliding-window-counter rate-limit simulators.

All time is supplied as explicit float timestamps (seconds); no wall clock is read.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


def _positive(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")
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
    decisions: tuple[Decision, ...]
    stats: SimulationStats


class TokenBucket:
    def __init__(self, capacity: float, refill_rate: float) -> None:
        self.capacity = _positive("capacity", capacity)
        self.refill_rate = _positive("refill_rate", refill_rate)
        self._tokens = self.capacity
        self._last: float | None = None

    def _advance(self, now: float) -> None:
        if self._last is not None:
            if now < self._last:
                raise ValueError("timestamps must be non-decreasing")
            self._tokens = min(
                self.capacity, self._tokens + (now - self._last) * self.refill_rate
            )
        self._last = now

    def request(self, now: float, cost: float = 1.0) -> Decision:
        now = _timestamp(now)
        cost = _positive("cost", cost)
        if cost > self.capacity:
            raise ValueError("cost exceeds capacity")
        self._advance(now)
        if self._tokens >= cost:
            self._tokens -= cost
            return Decision(now, True, 0.0, self._tokens)
        wait = (cost - self._tokens) / self.refill_rate
        return Decision(now, False, wait, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter: weights the previous fixed window's count."""

    def __init__(self, limit: int, window_s: float) -> None:
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        self._window_start: float | None = None
        self._current = 0
        self._previous = 0
        self._last: float | None = None

    def _advance(self, now: float) -> None:
        if self._last is not None and now < self._last:
            raise ValueError("timestamps must be non-decreasing")
        self._last = now
        if self._window_start is None:
            self._window_start = now
            return
        elapsed = math.floor((now - self._window_start) / self.window_s)
        if elapsed >= 1:
            self._previous = self._current if elapsed == 1 else 0
            self._current = 0
            self._window_start += elapsed * self.window_s

    def _estimate(self, now: float) -> float:
        assert self._window_start is not None
        frac = (now - self._window_start) / self.window_s
        return self._previous * max(0.0, 1.0 - frac) + self._current

    def request(self, now: float) -> Decision:
        now = _timestamp(now)
        self._advance(now)
        est = self._estimate(now)
        if est + 1 <= self.limit + 1e-12:
            self._current += 1
            return Decision(now, True, 0.0, max(0.0, self.limit - est - 1))
        return Decision(
            now, False, self._retry_after(now), max(0.0, self.limit - est)
        )

    def _retry_after(self, now: float) -> float:
        start = self._window_start
        assert start is not None
        end = start + self.window_s
        # Within this window the previous weight decays linearly; solve
        # previous * (1 - frac) + current + 1 <= limit for frac.
        if self._previous > 0:
            room = self.limit - self._current - 1
            if room >= 0:
                frac = 1.0 - room / self._previous
                t = start + max(0.0, frac) * self.window_s
                if t <= end:
                    return max(0.0, t - now)
        # Otherwise wait into the next window, where current becomes previous.
        t = end
        if self._current + 1 > self.limit:
            t = end + self.window_s * (1.0 - (self.limit - 1) / self._current)
        return max(0.0, t - now)


def simulate(
    limiter: TokenBucket | SlidingWindowCounter, timestamps: list[float]
) -> SimulationResult:
    """Run a trace of request timestamps through a limiter."""
    last: float | None = None
    for raw in timestamps:
        t = _timestamp(raw)
        if last is not None and t < last:
            raise ValueError("trace timestamps must be non-decreasing")
        last = t
    decisions = tuple(limiter.request(t) for t in timestamps)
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
