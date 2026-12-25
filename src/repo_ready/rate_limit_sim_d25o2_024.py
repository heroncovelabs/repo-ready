"""Deterministic rate-limit simulators for API quotas.

Pure standard library.  Two limiters are driven by explicit float timestamps
supplied by the caller; no wall-clock time is ever read:

- :class:`TokenBucket`: starts full with ``capacity`` tokens, refills at
  ``rate`` tokens per second up to ``capacity``, and spends one token per
  allowed request.  A burst of up to ``capacity`` requests is absorbed at once.
- :class:`SlidingWindowCounter`: admits at most ``limit`` requests in any
  window ``(t - window_s, t]``.  Only allowed requests occupy the window.

Each ``allow(timestamp)`` call returns a :class:`Decision` with the allow or
deny outcome, ``retry_after_s`` (seconds until the next request would be
allowed, ``0.0`` when allowed) and ``remaining`` (tokens or slots left after
the decision).  :func:`simulate_token_bucket` and
:func:`simulate_sliding_window` run a whole trace and aggregate
:class:`SimulationStats`.

Invalid parameters, non-finite or non-numeric timestamps, and traces whose
timestamps go backwards raise :class:`ValueError` (fail-closed).
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "Decision",
    "SimulationResult",
    "SimulationStats",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate_sliding_window",
    "simulate_token_bucket",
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
    """Aggregate counts for a simulated trace."""

    total: int
    allowed: int
    rejected: int
    rejection_rate: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions in trace order plus aggregate stats."""

    decisions: tuple[Decision, ...]
    stats: SimulationStats


def _finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    return number


def _positive(value: object, name: str) -> float:
    number = _finite(value, name)
    if number <= 0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return number


def _check_monotonic(last: float | None, now: float) -> None:
    if last is not None and now < last:
        raise ValueError(
            f"timestamps must be non-decreasing: {now!r} follows {last!r}"
        )


class TokenBucket:
    """Token bucket limiter with ``rate`` tokens/s and ``capacity`` tokens.

    ``capacity`` must be at least one token so that a request can ever be
    allowed.  The bucket starts full.
    """

    def __init__(self, rate: float, capacity: float) -> None:
        self.rate = _positive(rate, "rate")
        self.capacity = _positive(capacity, "capacity")
        if self.capacity < 1:
            raise ValueError(f"capacity must be at least 1 token, got {capacity!r}")
        self._tokens = self.capacity
        self._last: float | None = None

    def allow(self, timestamp: float) -> Decision:
        """Decide one request arriving at ``timestamp`` (seconds)."""
        now = _finite(timestamp, "timestamp")
        _check_monotonic(self._last, now)
        if self._last is not None:
            elapsed = now - self._last
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate)
        self._last = now
        if self._tokens >= 1.0:
            self._tokens -= 1.0
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (1.0 - self._tokens) / self.rate
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding window counter admitting at most ``limit`` requests per window.

    A request at ``t`` counts only the allowed requests in ``(t - window_s, t]``.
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

    def allow(self, timestamp: float) -> Decision:
        """Decide one request arriving at ``timestamp`` (seconds)."""
        now = _finite(timestamp, "timestamp")
        _check_monotonic(self._last, now)
        self._last = now
        cutoff = now - self.window_s
        while self._events and self._events[0] <= cutoff:
            self._events.popleft()
        if len(self._events) < self.limit:
            self._events.append(now)
            return Decision(now, True, 0.0, float(self.limit - len(self._events)))
        retry_after = self._events[0] + self.window_s - now
        return Decision(now, False, retry_after, 0.0)


def _run(limiter: TokenBucket | SlidingWindowCounter, trace: Iterable[float]) -> SimulationResult:
    decisions = tuple(limiter.allow(timestamp) for timestamp in trace)
    total = len(decisions)
    allowed = sum(1 for d in decisions if d.allowed)
    rejected = total - allowed
    rejection_rate = rejected / total if total else 0.0
    stats = SimulationStats(
        total=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejection_rate,
    )
    return SimulationResult(decisions=decisions, stats=stats)


def simulate_token_bucket(
    trace: Iterable[float], *, rate: float, capacity: float
) -> SimulationResult:
    """Run ``trace`` (non-decreasing timestamps) through a new token bucket."""
    return _run(TokenBucket(rate, capacity), trace)


def simulate_sliding_window(
    trace: Iterable[float], *, limit: int, window_s: float
) -> SimulationResult:
    """Run ``trace`` (non-decreasing timestamps) through a new sliding window."""
    return _run(SlidingWindowCounter(limit, window_s), trace)
