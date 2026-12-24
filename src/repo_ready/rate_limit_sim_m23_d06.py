"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven by explicit float timestamps (seconds)
supplied by the caller.  No wall-clock time is read, so every run is exactly
reproducible:

* ``TokenBucket`` refills continuously at ``rate_per_s`` up to ``capacity``
  tokens and admits a request when enough tokens are available.  A full bucket
  absorbs a burst of up to ``capacity`` requests.
* ``SlidingWindowCounter`` admits at most ``limit`` requests in any window of
  ``window_s`` seconds ending at the current timestamp.

``simulate_trace`` replays a bursty trace of timestamps through a limiter and
returns per-request decisions plus aggregate rejection statistics.

Invalid parameters and non-monotonic or non-finite timestamps raise
``ValueError`` before any limiter state is changed (fail-closed).
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

_TOLERANCE = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``retry_after_s`` is ``0.0`` for allowed requests and the earliest number of
    seconds after ``timestamp`` at which the request would be admitted for
    denied ones.  ``remaining`` is the quota left after the decision.
    """

    allowed: bool
    timestamp: float
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class TraceStats:
    """Aggregate rejection statistics for a simulated trace."""

    total: int
    allowed: int
    denied: int
    rejection_rate: float
    max_retry_after_s: float


@dataclass(frozen=True)
class TraceResult:
    """Per-request decisions and aggregate statistics for a trace."""

    decisions: tuple[Decision, ...]
    stats: TraceStats


class Limiter(Protocol):
    """Anything that can decide one request at an explicit timestamp."""

    def try_acquire(self, timestamp: float) -> Decision: ...


def _finite_timestamp(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite number")
    return result


def _finite_positive(name: str, value: object) -> float:
    result = _finite_timestamp(name, value)
    if result <= 0.0:
        raise ValueError(f"{name} must be a positive number")
    return result


def _finite_non_negative(name: str, value: object) -> float:
    result = _finite_timestamp(name, value)
    if result < 0.0:
        raise ValueError(f"{name} must be non-negative")
    return result


def _positive_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


class TokenBucket:
    """Token bucket with continuous refill, driven by explicit timestamps.

    The bucket starts with ``initial_tokens`` (default: full capacity) and its
    clock starts at the first request.  Each request consumes ``cost`` tokens.
    """

    def __init__(
        self,
        rate_per_s: float,
        capacity: float,
        initial_tokens: float | None = None,
    ) -> None:
        self.rate_per_s = _finite_positive("rate_per_s", rate_per_s)
        self.capacity = _finite_positive("capacity", capacity)
        if initial_tokens is None:
            tokens = self.capacity
        else:
            tokens = _finite_non_negative("initial_tokens", initial_tokens)
            if tokens > self.capacity:
                raise ValueError("initial_tokens must not exceed capacity")
        self._tokens = tokens
        self._last: float | None = None

    @property
    def tokens(self) -> float:
        """Tokens available as of the most recent request timestamp."""
        return self._tokens

    def try_acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Decide one request of ``cost`` tokens at ``timestamp``."""
        now = _finite_timestamp("timestamp", timestamp)
        needed = _finite_positive("cost", cost)
        if needed > self.capacity:
            raise ValueError("cost must not exceed capacity")
        if self._last is not None and now < self._last:
            raise ValueError("timestamps must be monotonic non-decreasing")

        if self._last is None:
            self._last = now
        else:
            elapsed = now - self._last
            self._tokens = min(
                self.capacity, self._tokens + elapsed * self.rate_per_s
            )
            self._last = now

        if self._tokens + _TOLERANCE >= needed:
            self._tokens = max(0.0, self._tokens - needed)
            return Decision(True, now, 0.0, self._tokens)

        retry_after = (needed - self._tokens) / self.rate_per_s
        return Decision(False, now, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter admitting at most ``limit`` requests per window.

    A request at time ``t`` counts earlier admitted requests whose timestamp is
    strictly greater than ``t - window_s``.  Denied requests are not recorded.
    """

    def __init__(self, limit: int, window_s: float) -> None:
        self.limit = _positive_int("limit", limit)
        self.window_s = _finite_positive("window_s", window_s)
        self._events: deque[float] = deque()
        self._last: float | None = None

    def try_acquire(self, timestamp: float) -> Decision:
        """Decide one request at ``timestamp``."""
        now = _finite_timestamp("timestamp", timestamp)
        if self._last is not None and now < self._last:
            raise ValueError("timestamps must be monotonic non-decreasing")
        self._last = now

        cutoff = now - self.window_s
        while self._events and self._events[0] <= cutoff:
            self._events.popleft()

        if len(self._events) < self.limit:
            self._events.append(now)
            remaining = float(self.limit - len(self._events))
            return Decision(True, now, 0.0, remaining)

        remaining = float(self.limit - len(self._events))
        retry_after = self._events[0] + self.window_s - now
        return Decision(False, now, retry_after, remaining)


def simulate_trace(limiter: Limiter, timestamps: Iterable[float]) -> TraceResult:
    """Replay ``timestamps`` through ``limiter`` and collect decisions and stats.

    The whole trace is validated before the first decision is made, so an
    invalid trace leaves the limiter untouched.  An empty trace yields zero
    counts and a rejection rate of ``0.0``.
    """
    trace = [_finite_timestamp("timestamp", t) for t in timestamps]
    for previous, current in zip(trace, trace[1:]):
        if current < previous:
            raise ValueError("timestamps must be monotonic non-decreasing")

    decisions = tuple(limiter.try_acquire(t) for t in trace)
    total = len(decisions)
    allowed = sum(1 for d in decisions if d.allowed)
    denied = total - allowed
    rejection_rate = denied / total if total else 0.0
    max_retry = max((d.retry_after_s for d in decisions if not d.allowed), default=0.0)
    stats = TraceStats(
        total=total,
        allowed=allowed,
        denied=denied,
        rejection_rate=rejection_rate,
        max_retry_after_s=max_retry,
    )
    return TraceResult(decisions=decisions, stats=stats)
