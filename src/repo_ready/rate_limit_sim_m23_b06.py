"""Deterministic token-bucket and sliding-window-counter rate-limit simulators.

Both limiters are driven purely by explicit float timestamps (seconds) passed
by the caller; no wall clock is ever read, so a trace always replays to the
same decisions.  Only the Python standard library is used.

Token bucket
------------
The bucket starts full with ``capacity`` tokens and refills continuously at
``rate_per_s`` tokens per second, never exceeding ``capacity``.  A request of
``cost`` tokens is allowed when enough tokens are available; otherwise
``retry_after_s = (cost - tokens) / rate_per_s``.

Sliding window counter
----------------------
Time is split into fixed windows of ``window_s`` seconds aligned to ``t = 0``.
The request count of the previous window is weighted by how much of it still
overlaps the sliding window::

    estimate = previous * (1 - elapsed / window_s) + current

A request is allowed when ``estimate + cost <= limit``.  ``remaining`` is
``limit - estimate`` after the decision; ``retry_after_s`` is the earliest
delay after which the same request would be allowed.

Validation is fail-closed: non-positive rates, capacities, limits or windows,
costs above the capacity, non-finite timestamps and timestamps that go
backwards all raise :class:`ValueError` before any state is changed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Protocol

__all__ = [
    "Decision",
    "SimulationResult",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate",
]

# Absorbs float rounding so that retrying exactly after ``retry_after_s`` succeeds.
_EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


class Limiter(Protocol):
    def allow(self, now: float, cost: float = 1.0) -> Decision: ...


def _positive(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return number


def _timestamp(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"timestamp must be a number, got {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"timestamp must be finite, got {value!r}")
    return number


def _check_monotonic(last: float | None, now: float) -> None:
    if last is not None and now < last:
        raise ValueError(f"timestamp {now!r} is earlier than previous timestamp {last!r}")


def _cost(value: object, maximum: float) -> float:
    cost = _positive("cost", value)
    if cost > maximum:
        raise ValueError(f"cost {cost!r} exceeds the limiter maximum {maximum!r}")
    return cost


class TokenBucket:
    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _positive("rate_per_s", rate_per_s)
        self.capacity = _positive("capacity", capacity)
        self._tokens = self.capacity
        self._last: float | None = None

    def allow(self, now: float, cost: float = 1.0) -> Decision:
        now = _timestamp(now)
        _check_monotonic(self._last, now)
        cost = _cost(cost, self.capacity)
        if self._last is not None:
            refilled = self._tokens + (now - self._last) * self.rate_per_s
            self._tokens = min(self.capacity, refilled)
        self._last = now
        if self._tokens + _EPSILON >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(now, True, 0.0, self._tokens)
        retry_after_s = (cost - self._tokens) / self.rate_per_s
        return Decision(now, False, retry_after_s, self._tokens)


class SlidingWindowCounter:
    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        self._window_index: int | None = None
        self._previous = 0.0
        self._current = 0.0
        self._last: float | None = None

    def allow(self, now: float, cost: float = 1.0) -> Decision:
        now = _timestamp(now)
        _check_monotonic(self._last, now)
        cost = _cost(cost, self.limit)
        self._last = now
        self._advance(now)
        elapsed = now - self._window_index * self.window_s
        estimate = self._estimate(elapsed)
        if estimate + cost <= self.limit + _EPSILON:
            self._current += cost
            return Decision(now, True, 0.0, max(0.0, self.limit - estimate - cost))
        retry_after_s = self._retry_after(elapsed, cost)
        return Decision(now, False, retry_after_s, max(0.0, self.limit - estimate))

    def _advance(self, now: float) -> None:
        index = math.floor(now / self.window_s)
        if self._window_index is None or index > self._window_index + 1:
            self._previous, self._current = 0.0, 0.0
        elif index == self._window_index + 1:
            self._previous, self._current = self._current, 0.0
        self._window_index = index

    def _estimate(self, elapsed: float) -> float:
        weight = max(0.0, 1.0 - elapsed / self.window_s)
        return self._previous * weight + self._current

    def _retry_after(self, elapsed: float, cost: float) -> float:
        headroom = self.limit - self._current - cost
        if headroom >= 0 and self._previous > 0:
            # The previous window's weight decays enough within this window.
            needed = self.window_s * (1.0 - headroom / self._previous)
            return max(0.0, needed - elapsed)
        # Wait for the next window, where the current count becomes the previous one.
        needed = self.window_s * (1.0 - (self.limit - cost) / self._current)
        return (self.window_s - elapsed) + max(0.0, needed)


def simulate(limiter: Limiter, timestamps: Iterable[float], cost: float = 1.0) -> SimulationResult:
    """Replay a request trace through ``limiter`` and aggregate the decisions."""
    trace = [_timestamp(value) for value in timestamps]
    for previous, current in zip(trace, trace[1:]):
        _check_monotonic(previous, current)
    decisions = tuple(limiter.allow(now, cost) for now in trace)
    allowed = sum(1 for decision in decisions if decision.allowed)
    rejected = len(decisions) - allowed
    return SimulationResult(
        decisions=decisions,
        total=len(decisions),
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / len(decisions) if decisions else 0.0,
        max_retry_after_s=max((decision.retry_after_s for decision in decisions), default=0.0),
    )
