"""Deterministic rate-limit simulators for API quotas.

Pure standard library.  Two limiters are provided, both driven by explicit
float timestamps (seconds); no wall-clock time is ever read:

- :class:`TokenBucket`: holds up to ``capacity`` tokens, starts full, refills
  continuously at ``rate`` tokens per second and spends ``cost`` tokens per
  allowed request.  A burst of up to ``capacity`` is absorbed at once.
- :class:`SlidingWindowCounter`: allows at most ``limit`` accepted requests in
  any window ``(t - window_s, t]`` ending at the request time ``t``.

Each ``request(timestamp, ...)`` call returns a :class:`Decision` with the
allow/deny outcome, ``retry_after_s`` (0.0 when allowed, otherwise the seconds
until the same request would be allowed) and ``remaining`` (tokens left, or
accepted slots left in the window).  Denied requests never consume quota.

:func:`simulate_token_bucket` and :func:`simulate_sliding_window` replay a
trace of timestamps and return a :class:`SimulationResult` with per-request
decisions and aggregate rejection statistics.

Invalid parameters and malformed or non-monotonic traces raise
:class:`ValueError` (fail-closed).
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "Decision",
    "SimulationResult",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate_sliding_window",
    "simulate_token_bucket",
]

# Tolerance for float token arithmetic, so that exact refills such as
# 0.1 * 10 tokens are not rejected by a rounding error.
_EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of one request made at ``timestamp``."""

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions of a trace plus aggregate rejection statistics."""

    decisions: tuple[Decision, ...]
    allowed: int
    denied: int
    rejection_rate: float
    max_retry_after_s: float


def _finite_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def _positive(value: object, name: str) -> float:
    number = _finite_float(value, name)
    if number <= 0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return number


def _positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return value


class _Clock:
    """Rejects timestamps that are non-finite or move backwards in time."""

    def __init__(self) -> None:
        self._last: float | None = None

    def check(self, timestamp: object) -> float:
        now = _finite_float(timestamp, "timestamp")
        if self._last is not None and now < self._last:
            raise ValueError(
                f"timestamps must be non-decreasing: {now!r} follows {self._last!r}"
            )
        self._last = now
        return now


class TokenBucket:
    """Continuous-refill token bucket driven by explicit timestamps.

    The bucket starts full with ``capacity`` tokens.  ``rate`` is tokens added
    per second, capped at ``capacity``.  Both must be positive and finite.
    """

    def __init__(self, rate: float, capacity: float) -> None:
        self.rate = _positive(rate, "rate")
        self.capacity = _positive(capacity, "capacity")
        self._tokens = self.capacity
        self._last: float | None = None
        self._clock = _Clock()

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Try to spend ``cost`` tokens at ``timestamp``.

        ``cost`` must be positive, finite and no larger than ``capacity``
        (otherwise it could never be allowed, so it is rejected up front).
        When denied, ``retry_after_s`` is the time the bucket needs to refill
        to ``cost`` tokens at ``rate``.
        """
        cost = _positive(cost, "cost")
        if cost > self.capacity:
            raise ValueError(
                f"cost {cost!r} exceeds capacity {self.capacity!r}; it can never be allowed"
            )
        now = self._clock.check(timestamp)
        if self._last is not None:
            refill = (now - self._last) * self.rate
            self._tokens = min(self.capacity, self._tokens + refill)
        self._last = now

        if self._tokens + _EPSILON >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(now, True, 0.0, self._tokens)
        retry = (cost - self._tokens) / self.rate
        return Decision(now, False, retry, self._tokens)


class SlidingWindowCounter:
    """Allow at most ``limit`` accepted requests in any ``window_s`` window.

    A request at time ``t`` counts the accepted requests with timestamps in
    ``(t - window_s, t]``.  ``limit`` is a positive integer and ``window_s``
    a positive finite number of seconds.
    """

    def __init__(self, limit: int, window_s: float) -> None:
        self.limit = _positive_int(limit, "limit")
        self.window_s = _positive(window_s, "window_s")
        self._accepted: deque[float] = deque()
        self._clock = _Clock()

    def request(self, timestamp: float) -> Decision:
        """Try to accept one request at ``timestamp``.

        When denied, ``retry_after_s`` is the time until the oldest accepted
        request leaves the window, which is when a slot frees up.
        """
        now = self._clock.check(timestamp)
        while self._accepted and self._accepted[0] <= now - self.window_s:
            self._accepted.popleft()

        if len(self._accepted) < self.limit:
            self._accepted.append(now)
            remaining = float(self.limit - len(self._accepted))
            return Decision(now, True, 0.0, remaining)
        retry = self._accepted[0] + self.window_s - now
        return Decision(now, False, retry, 0.0)


def _summarise(decisions: list[Decision]) -> SimulationResult:
    allowed = sum(1 for d in decisions if d.allowed)
    denied = len(decisions) - allowed
    rate = denied / len(decisions) if decisions else 0.0
    max_retry = max((d.retry_after_s for d in decisions if not d.allowed), default=0.0)
    return SimulationResult(
        decisions=tuple(decisions),
        allowed=allowed,
        denied=denied,
        rejection_rate=rate,
        max_retry_after_s=max_retry,
    )


def _trace(timestamps: Iterable[float]) -> list[float]:
    if isinstance(timestamps, (str, bytes)):
        raise ValueError("timestamps must be an iterable of numbers, not text")
    return list(timestamps)


def simulate_token_bucket(
    timestamps: Iterable[float],
    *,
    rate: float,
    capacity: float,
    cost: float = 1.0,
) -> SimulationResult:
    """Replay ``timestamps`` (non-decreasing seconds) through a token bucket.

    Returns per-request decisions and rejection statistics.  An empty trace
    yields zero counts and a rejection rate of 0.0.
    """
    bucket = TokenBucket(rate, capacity)
    _positive(cost, "cost")
    decisions = [bucket.request(ts, cost) for ts in _trace(timestamps)]
    return _summarise(decisions)


def simulate_sliding_window(
    timestamps: Iterable[float],
    *,
    limit: int,
    window_s: float,
) -> SimulationResult:
    """Replay ``timestamps`` (non-decreasing seconds) through a sliding window.

    Returns per-request decisions and rejection statistics.  An empty trace
    yields zero counts and a rejection rate of 0.0.
    """
    counter = SlidingWindowCounter(limit, window_s)
    decisions = [counter.request(ts) for ts in _trace(timestamps)]
    return _summarise(decisions)
