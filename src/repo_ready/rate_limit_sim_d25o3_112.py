"""Deterministic rate-limit simulators for API quotas.

Pure standard library.  Two limiters are provided, both driven entirely by
explicit float timestamps (no wall-clock calls), so a trace always produces
the same decisions:

- :class:`TokenBucket`: tokens refill continuously at ``rate`` per second up
  to ``capacity``; a request of ``cost`` tokens is allowed when that many
  tokens are available.  Bursts up to ``capacity`` are absorbed immediately.
- :class:`SlidingWindowCounter`: at most ``limit`` allowed requests may fall
  in any window of ``window_s`` seconds.  An allowed request at time ``t0``
  stops counting once ``now - t0 >= window_s``.

Each ``request`` returns a :class:`Decision` with the allow/deny outcome,
``retry_after_s`` (0.0 when allowed, otherwise the seconds until the request
would be allowed) and ``remaining`` (tokens or quota left after the decision).

:func:`simulate` runs a whole trace through a limiter and returns the
decisions plus :class:`SimulationStats`.

Invalid parameters, non-finite or non-numeric values and timestamps that go
backwards raise :class:`ValueError` (fail-closed).
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

__all__ = [
    "Decision",
    "SimulationResult",
    "SimulationStats",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate",
]


@dataclass(frozen=True)
class Decision:
    """Outcome of one request at ``timestamp``."""

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationStats:
    """Aggregate counts for a simulated trace; ``rejection_rate`` is 0.0 when empty."""

    total: int
    allowed: int
    denied: int
    rejection_rate: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions in trace order plus aggregate stats."""

    decisions: tuple[Decision, ...]
    stats: SimulationStats


class Limiter(Protocol):
    def request(self, timestamp: float) -> Decision: ...


def _finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return result


def _positive(value: object, name: str) -> float:
    result = _finite(value, name)
    if result <= 0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return result


def _check_monotonic(now: float, last: float | None) -> None:
    if last is not None and now < last:
        raise ValueError(f"timestamp {now!r} goes backwards from {last!r}")


class TokenBucket:
    """Token bucket refilled at ``rate`` tokens per second, holding at most ``capacity``.

    The bucket starts full unless ``initial`` (0 <= initial <= capacity) is given.
    Refill time starts at the first request.
    """

    def __init__(self, rate: float, capacity: float, initial: float | None = None) -> None:
        self.rate = _positive(rate, "rate")
        self.capacity = _positive(capacity, "capacity")
        start = self.capacity if initial is None else _finite(initial, "initial")
        if not 0 <= start <= self.capacity:
            raise ValueError(f"initial must be within [0, capacity], got {initial!r}")
        self._tokens = start
        self._last: float | None = None

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Try to take ``cost`` tokens at ``timestamp``."""
        now = _finite(timestamp, "timestamp")
        needed = _positive(cost, "cost")
        if needed > self.capacity:
            raise ValueError(f"cost {cost!r} exceeds capacity {self.capacity!r}")
        _check_monotonic(now, self._last)
        if self._last is not None:
            refilled = self._tokens + (now - self._last) * self.rate
            self._tokens = min(self.capacity, refilled)
        self._last = now
        if self._tokens >= needed:
            self._tokens -= needed
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (needed - self._tokens) / self.rate
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Allow at most ``limit`` requests in any sliding window of ``window_s`` seconds.

    Only allowed requests are counted.  A request at ``t0`` leaves the window
    at ``t0 + window_s``.
    """

    def __init__(self, limit: int, window_s: float) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError(f"limit must be an integer, got {limit!r}")
        if limit < 1:
            raise ValueError(f"limit must be at least 1, got {limit!r}")
        self.limit = limit
        self.window_s = _positive(window_s, "window_s")
        self._events: deque[float] = deque()
        self._last: float | None = None

    def request(self, timestamp: float) -> Decision:
        """Record a request at ``timestamp`` if the window has room."""
        now = _finite(timestamp, "timestamp")
        _check_monotonic(now, self._last)
        self._last = now
        cutoff = now - self.window_s
        while self._events and self._events[0] <= cutoff:
            self._events.popleft()
        if len(self._events) < self.limit:
            self._events.append(now)
            return Decision(now, True, 0.0, float(self.limit - len(self._events)))
        retry_after = self._events[0] + self.window_s - now
        return Decision(now, False, retry_after, 0.0)


def simulate(limiter: Limiter, timestamps: Iterable[float]) -> SimulationResult:
    """Run ``timestamps`` through ``limiter`` in order and aggregate the outcomes.

    The limiter is stateful: pass a fresh instance for each independent trace.
    Raises :class:`ValueError` for invalid or non-monotonic timestamps.
    """
    decisions = tuple(limiter.request(t) for t in timestamps)
    total = len(decisions)
    allowed = sum(1 for d in decisions if d.allowed)
    denied = total - allowed
    rejection_rate = denied / total if total else 0.0
    stats = SimulationStats(total=total, allowed=allowed, denied=denied, rejection_rate=rejection_rate)
    return SimulationResult(decisions=decisions, stats=stats)
