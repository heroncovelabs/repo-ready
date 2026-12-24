"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven entirely by explicit float timestamps
(seconds) supplied by the caller.  No wall-clock time is ever read, so the same
trace always produces the same decisions:

* ``TokenBucket(rate, capacity)`` refills ``rate`` tokens per second up to
  ``capacity`` tokens.  The bucket starts full, so an initial burst of up to
  ``capacity`` requests is absorbed.  Each request consumes one token.
* ``SlidingWindowCounter(limit, window_s)`` allows at most ``limit`` accepted
  requests in any half-open window ``(t - window_s, t]``.

``simulate`` replays a bursty trace of timestamps through a limiter and returns
per-request decisions together with aggregate rejection statistics.

Invalid parameters (non-positive or non-finite rates, capacities, limits or
windows) and invalid traces (non-finite timestamps, or timestamps that go
backwards) raise ``ValueError``.  Traces are fully validated before any request
is simulated, so a bad trace never produces partial results.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

__all__ = [
    "Decision",
    "SimulationReport",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate",
]


@dataclass(frozen=True)
class Decision:
    """Outcome of one request at ``timestamp``.

    ``retry_after_s`` is ``0.0`` for allowed requests and the earliest number of
    seconds after ``timestamp`` at which a retry would be allowed otherwise.
    ``remaining`` is the whole number of requests (tokens for the bucket) still
    available after this decision.
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationReport:
    """Per-request decisions and aggregate statistics for one trace."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    denied: int
    rejection_rate: float


class Limiter(Protocol):
    def try_acquire(self, timestamp: float) -> Decision: ...


def _positive_finite(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a positive finite number")
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be a positive finite number")
    return number


def _check_timestamp(timestamp: float, previous: float | None) -> float:
    if isinstance(timestamp, bool) or not isinstance(timestamp, (int, float)):
        raise ValueError("timestamp must be a finite number")
    number = float(timestamp)
    if not math.isfinite(number):
        raise ValueError("timestamp must be a finite number")
    if previous is not None and number < previous:
        raise ValueError("timestamps must be monotonic non-decreasing")
    return number


class TokenBucket:
    """Token bucket refilled at ``rate`` tokens/second, holding up to ``capacity``.

    The bucket starts full.  Each request consumes one token; a request is
    denied when fewer than one token is available.
    """

    def __init__(self, rate: float, capacity: float) -> None:
        self.rate = _positive_finite(rate, "rate")
        self.capacity = _positive_finite(capacity, "capacity")
        if self.capacity < 1.0:
            raise ValueError("capacity must be at least 1 token")
        self._tokens = self.capacity
        self._last: float | None = None

    def try_acquire(self, timestamp: float) -> Decision:
        now = _check_timestamp(timestamp, self._last)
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
    """Allow at most ``limit`` accepted requests in any ``window_s`` second window.

    A request at ``t`` counts accepted requests with timestamps in
    ``(t - window_s, t]``.  Denied requests are not recorded.
    """

    def __init__(self, limit: int, window_s: float) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("limit must be a positive integer")
        self.limit = limit
        self.window_s = _positive_finite(window_s, "window_s")
        self._accepted: deque[float] = deque()
        self._last: float | None = None

    def try_acquire(self, timestamp: float) -> Decision:
        now = _check_timestamp(timestamp, self._last)
        self._last = now
        window_start = now - self.window_s
        while self._accepted and self._accepted[0] <= window_start:
            self._accepted.popleft()

        if len(self._accepted) < self.limit:
            self._accepted.append(now)
            remaining = float(self.limit - len(self._accepted))
            return Decision(now, True, 0.0, remaining)

        retry_after = self._accepted[0] + self.window_s - now
        remaining = float(self.limit - len(self._accepted))
        return Decision(now, False, retry_after, remaining)


def simulate(limiter: Limiter, timestamps: Iterable[float]) -> SimulationReport:
    """Replay a trace of request timestamps through ``limiter``.

    The whole trace is validated (finite, non-decreasing) before any request is
    processed.  Returns per-request decisions and aggregate rejection stats.
    """
    trace = list(timestamps)
    previous: float | None = None
    for raw in trace:
        previous = _check_timestamp(raw, previous)

    decisions = tuple(limiter.try_acquire(raw) for raw in trace)
    allowed = sum(1 for d in decisions if d.allowed)
    total = len(decisions)
    denied = total - allowed
    rejection_rate = denied / total if total else 0.0
    return SimulationReport(
        decisions=decisions,
        total=total,
        allowed=allowed,
        denied=denied,
        rejection_rate=rejection_rate,
    )
