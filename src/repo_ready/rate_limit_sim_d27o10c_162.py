"""Deterministic rate-limit simulators for API quotas.

Pure standard library.  Time is supplied explicitly as float seconds; no
wall-clock calls are made, so every run is reproducible.

Two limiters are provided:

- :class:`TokenBucket`: holds up to ``capacity`` tokens, refilled continuously
  at ``rate`` tokens per second, starting full.  A request costs one token.
  Bursts up to ``capacity`` are absorbed; sustained traffic is limited to
  ``rate`` requests per second.
- :class:`SlidingWindowCounter`: allows at most ``limit`` requests whose
  timestamps fall within the last ``window_s`` seconds (inclusive of the
  boundary ``now - window_s``).

Both expose ``try_acquire(now)`` returning a :class:`Decision` with the
allow/deny outcome, ``retry_after_s`` (0.0 when allowed) and the remaining
quota.  :func:`simulate_trace` drives a limiter over a monotonic trace of
request timestamps and aggregates rejection statistics in :class:`TraceStats`.

Invalid parameters and non-monotonic timestamps raise :class:`ValueError`
(fail-closed).
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "Decision",
    "SlidingWindowCounter",
    "TokenBucket",
    "TraceStats",
    "simulate_trace",
]


@dataclass(frozen=True)
class Decision:
    """Outcome of one request: ``allowed``, wait ``retry_after_s`` and ``remaining``."""

    time: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class TraceStats:
    """Aggregate statistics of a simulated trace."""

    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float
    decisions: tuple[Decision, ...]


def _check_positive(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a positive number, got {value!r}")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be a finite positive number, got {value!r}")
    return number


def _check_time(value: object, name: str = "now") -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    return number


class TokenBucket:
    """Token-bucket limiter with explicit timestamps, starting full."""

    def __init__(self, rate: float, capacity: float) -> None:
        self.rate = _check_positive(rate, "rate")
        self.capacity = _check_positive(capacity, "capacity")
        self._tokens = self.capacity
        self._last: float | None = None

    @property
    def tokens(self) -> float:
        """Tokens currently stored, as of the last processed request."""
        return self._tokens

    def _refill(self, now: float) -> None:
        if self._last is None:
            self._last = now
            return
        if now < self._last:
            raise ValueError(f"timestamps must be non-decreasing: {now!r} < {self._last!r}")
        elapsed = now - self._last
        self._tokens = min(self.capacity, self._tokens + elapsed * self.rate)
        self._last = now

    def try_acquire(self, now: float, cost: float = 1.0) -> Decision:
        """Consume ``cost`` tokens at time ``now`` if available."""
        now = _check_time(now)
        cost = _check_positive(cost, "cost")
        if cost > self.capacity:
            raise ValueError(f"cost {cost!r} exceeds capacity {self.capacity!r}")
        self._refill(now)
        if self._tokens + 1e-12 >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(now, True, 0.0, self._tokens)
        retry = (cost - self._tokens) / self.rate
        return Decision(now, False, retry, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter allowing ``limit`` requests per ``window_s`` seconds."""

    def __init__(self, limit: int, window_s: float) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError(f"limit must be a positive integer, got {limit!r}")
        if limit <= 0:
            raise ValueError(f"limit must be a positive integer, got {limit!r}")
        self.limit = limit
        self.window_s = _check_positive(window_s, "window_s")
        self._events: deque[float] = deque()
        self._last: float | None = None

    def _evict(self, now: float) -> None:
        cutoff = now - self.window_s
        while self._events and self._events[0] <= cutoff:
            self._events.popleft()

    def try_acquire(self, now: float) -> Decision:
        """Record a request at ``now`` if the window has room."""
        now = _check_time(now)
        if self._last is not None and now < self._last:
            raise ValueError(f"timestamps must be non-decreasing: {now!r} < {self._last!r}")
        self._last = now
        self._evict(now)
        if len(self._events) < self.limit:
            self._events.append(now)
            remaining = float(self.limit - len(self._events))
            return Decision(now, True, 0.0, remaining)
        # Oldest event leaves the window at events[0] + window_s.
        retry = max(0.0, self._events[0] + self.window_s - now)
        return Decision(now, False, retry, 0.0)


def simulate_trace(limiter: TokenBucket | SlidingWindowCounter,
                   timestamps: Iterable[float]) -> TraceStats:
    """Drive ``limiter`` over ``timestamps`` and aggregate the decisions.

    Timestamps must be finite and non-decreasing; a violation raises
    :class:`ValueError`.  An empty trace yields zero counts and a rejection
    rate of 0.0.
    """
    if not isinstance(limiter, (TokenBucket, SlidingWindowCounter)):
        raise ValueError(f"unsupported limiter: {limiter!r}")
    decisions: list[Decision] = []
    previous: float | None = None
    for raw in timestamps:
        now = _check_time(raw, "timestamp")
        if previous is not None and now < previous:
            raise ValueError(f"timestamps must be non-decreasing: {now!r} < {previous!r}")
        previous = now
        decisions.append(limiter.try_acquire(now))
    total = len(decisions)
    allowed = sum(1 for d in decisions if d.allowed)
    rejected = total - allowed
    max_retry = max((d.retry_after_s for d in decisions), default=0.0)
    return TraceStats(
        total=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=(rejected / total) if total else 0.0,
        max_retry_after_s=max_retry,
        decisions=tuple(decisions),
    )
