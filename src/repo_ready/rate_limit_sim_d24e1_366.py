"""Deterministic rate-limit simulators for API quotas.

Both limiters are driven purely by caller-supplied float timestamps (seconds);
nothing here reads the wall clock, so a given trace always yields the same
decisions. Invalid parameters and out-of-order timestamps raise ``ValueError``
before any limiter state is changed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, List, Protocol, Tuple

# Tolerance for float drift when comparing refilled tokens / window estimates.
_EPS = 1e-9


@dataclass(frozen=True)
class Decision:
    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
    decisions: Tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


class Limiter(Protocol):
    def check(self, now: float) -> None: ...

    def acquire(self, now: float) -> Decision: ...


def _positive(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return float(value)


def _timestamp(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"timestamp must be a number, got {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"timestamp must be finite, got {value!r}")
    return float(value)


class _MonotonicClock:
    def __init__(self) -> None:
        self._last: float | None = None

    def check(self, now: float) -> None:
        now = _timestamp(now)
        if self._last is not None and now < self._last:
            raise ValueError(f"timestamp {now} precedes previous timestamp {self._last}")

    def _advance(self, now: float) -> float:
        self.check(now)
        self._last = float(now)
        return self._last


class TokenBucket(_MonotonicClock):
    """Bucket holding up to ``capacity`` tokens, refilled at ``rate_per_s``."""

    def __init__(self, rate_per_s: float, capacity: float, cost: float = 1.0) -> None:
        super().__init__()
        self.rate_per_s = _positive("rate_per_s", rate_per_s)
        self.capacity = _positive("capacity", capacity)
        self.cost = _positive("cost", cost)
        if self.cost > self.capacity:
            raise ValueError("cost must not exceed capacity")
        self.tokens = self.capacity
        self._updated: float | None = None

    def acquire(self, now: float) -> Decision:
        now = self._advance(now)
        if self._updated is not None:
            elapsed = now - self._updated
            self.tokens = min(self.capacity, self.tokens + elapsed * self.rate_per_s)
        self._updated = now
        if self.tokens + _EPS >= self.cost:
            self.tokens = max(0.0, self.tokens - self.cost)
            return Decision(now, True, 0.0, self.tokens)
        retry_after = (self.cost - self.tokens) / self.rate_per_s
        return Decision(now, False, retry_after, self.tokens)


class SlidingWindowCounter(_MonotonicClock):
    """Fixed windows of ``window_s`` aligned to t=0, blended by overlap.

    The estimated usage at offset ``e`` into the current window is
    ``previous * (1 - e / window_s) + current``; a request is allowed when the
    estimate plus its cost stays within ``limit``.
    """

    def __init__(self, limit: float, window_s: float, cost: float = 1.0) -> None:
        super().__init__()
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        self.cost = _positive("cost", cost)
        if self.cost > self.limit:
            raise ValueError("cost must not exceed limit")
        self._index: int | None = None
        self.previous = 0.0
        self.current = 0.0

    def _roll(self, now: float) -> float:
        index = math.floor(now / self.window_s)
        if self._index is not None and index != self._index:
            self.previous = self.current if index == self._index + 1 else 0.0
            self.current = 0.0
        self._index = index
        return now - index * self.window_s

    def _estimate(self, offset: float) -> float:
        return self.previous * (1.0 - offset / self.window_s) + self.current

    def _retry_after(self, offset: float) -> float:
        budget = self.limit - self.cost - self.current
        if budget >= 0 and self.previous > 0:
            # Wait for the previous window's weight to decay within this window.
            target = self.window_s * (1.0 - budget / self.previous)
            if target < self.window_s:
                return max(0.0, target - offset)
        # Otherwise wait into the next window, where current becomes previous.
        to_next = self.window_s - offset
        if self.current <= 0:
            return to_next
        target = self.window_s * (1.0 - (self.limit - self.cost) / self.current)
        return to_next + max(0.0, target)

    def acquire(self, now: float) -> Decision:
        now = self._advance(now)
        offset = self._roll(now)
        estimate = self._estimate(offset)
        if estimate + self.cost <= self.limit + _EPS:
            self.current += self.cost
            remaining = max(0.0, self.limit - self._estimate(offset))
            return Decision(now, True, 0.0, remaining)
        remaining = max(0.0, self.limit - estimate)
        return Decision(now, False, self._retry_after(offset), remaining)


def simulate(limiter: Limiter, timestamps: Iterable[float]) -> SimulationResult:
    """Run a request trace through ``limiter`` and aggregate the outcome.

    The whole trace is validated (finite, non-decreasing, not earlier than the
    limiter's last seen timestamp) before any request is applied.
    """
    trace = [_timestamp(t) for t in timestamps]
    if trace:
        limiter.check(trace[0])
    for earlier, later in zip(trace, trace[1:]):
        if later < earlier:
            raise ValueError(f"trace is not monotonic: {later} follows {earlier}")
    decisions: List[Decision] = [limiter.acquire(t) for t in trace]
    allowed = sum(1 for d in decisions if d.allowed)
    rejected = len(decisions) - allowed
    return SimulationResult(
        decisions=tuple(decisions),
        total=len(decisions),
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / len(decisions) if decisions else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
