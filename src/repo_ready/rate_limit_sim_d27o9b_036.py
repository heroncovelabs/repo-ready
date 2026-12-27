"""Deterministic token-bucket and sliding-window-counter rate-limit simulators.

All limiters are driven by explicit float timestamps (seconds); no wall-clock
calls are made. Invalid parameters or non-monotonic input raise ValueError.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

_EPS = 1e-9


def _number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def _positive(name: str, value: object) -> float:
    value = _number(name, value)
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request."""

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationStats:
    """Aggregate statistics of a simulated trace."""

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
    """Token bucket: ``capacity`` tokens, refilled at ``refill_rate`` per second."""

    def __init__(self, capacity: float, refill_rate: float) -> None:
        self.capacity = _positive("capacity", capacity)
        self.refill_rate = _positive("refill_rate", refill_rate)
        self._tokens = self.capacity
        self._last: float | None = None

    def _advance(self, now: object) -> float:
        now = _number("timestamp", now)
        if self._last is not None:
            if now < self._last:
                raise ValueError("timestamps must be non-decreasing")
            self._tokens = min(
                self.capacity, self._tokens + (now - self._last) * self.refill_rate
            )
        self._last = now
        return now

    def request(self, now: float, cost: float = 1.0) -> Decision:
        cost = _positive("cost", cost)
        if cost > self.capacity:
            raise ValueError("cost exceeds capacity")
        now = self._advance(now)
        if self._tokens + _EPS >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(now, True, 0.0, self._tokens)
        retry = (cost - self._tokens) / self.refill_rate
        return Decision(now, False, retry, self._tokens)

    def tokens(self, now: float) -> float:
        self._advance(now)
        return self._tokens


class SlidingWindowCounter:
    """Sliding-window-counter limiter (previous window weighted + current window)."""

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        self._start: float | None = None
        self._current = 0.0
        self._previous = 0.0
        self._last: float | None = None

    def _roll(self, now: object) -> float:
        now = _number("timestamp", now)
        if self._last is not None and now < self._last:
            raise ValueError("timestamps must be non-decreasing")
        self._last = now
        if self._start is None:
            self._start = now
            return now
        elapsed = now - self._start
        if elapsed >= self.window_s:
            n = math.floor(elapsed / self.window_s)
            self._previous = self._current if n == 1 else 0.0
            self._current = 0.0
            self._start += n * self.window_s
        return now

    def _used(self, now: float) -> float:
        assert self._start is not None
        frac = min(1.0, max(0.0, (now - self._start) / self.window_s))
        return self._previous * (1.0 - frac) + self._current

    def request(self, now: float, cost: float = 1.0) -> Decision:
        cost = _positive("cost", cost)
        if cost > self.limit:
            raise ValueError("cost exceeds limit")
        now = self._roll(now)
        used = self._used(now)
        if used + cost <= self.limit + _EPS:
            self._current += cost
            return Decision(now, True, 0.0, max(0.0, self.limit - used - cost))
        return Decision(
            now, False, self._retry_after(now, cost), max(0.0, self.limit - used)
        )

    def _retry_after(self, now: float, cost: float) -> float:
        """Earliest delay after which a request of ``cost`` would be admitted."""
        assert self._start is not None
        start, prev, cur, t = self._start, self._previous, self._current, now
        for _ in range(3):
            end = start + self.window_s
            need = self.limit - cost - cur
            if need >= -_EPS:
                if prev <= 0:
                    return max(0.0, t - now)
                t_solve = max(t, start + self.window_s * (1.0 - need / prev))
                if t_solve < end:
                    return t_solve - now
            prev, cur, start = cur, 0.0, end
            t = max(t, start)
        return max(0.0, t - now)


def _parse_trace(trace: Iterable[object]) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    last: float | None = None
    for item in trace:
        if isinstance(item, (tuple, list)):
            if len(item) != 2:
                raise ValueError("trace entries must be timestamp or (timestamp, cost)")
            ts, cost = item
        else:
            ts, cost = item, 1.0
        ts = _number("timestamp", ts)
        cost = _positive("cost", cost)
        if last is not None and ts < last:
            raise ValueError("trace timestamps must be non-decreasing")
        last = ts
        out.append((ts, cost))
    return out


def simulate(
    limiter: TokenBucket | SlidingWindowCounter, trace: Iterable[object]
) -> SimulationResult:
    """Run timestamps (or ``(timestamp, cost)`` pairs) through a limiter."""
    entries = _parse_trace(trace)
    decisions = tuple(limiter.request(ts, cost) for ts, cost in entries)
    total = len(decisions)
    allowed = sum(1 for d in decisions if d.allowed)
    stats = SimulationStats(
        total=total,
        allowed=allowed,
        rejected=total - allowed,
        rejection_rate=((total - allowed) / total) if total else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
    return SimulationResult(decisions, stats)


def simulate_token_bucket(
    capacity: float, refill_rate: float, trace: Iterable[object]
) -> SimulationResult:
    return simulate(TokenBucket(capacity, refill_rate), trace)


def simulate_sliding_window(
    limit: float, window_s: float, trace: Iterable[object]
) -> SimulationResult:
    return simulate(SlidingWindowCounter(limit, window_s), trace)
