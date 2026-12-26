"""Deterministic rate-limit simulators for API quotas.

Pure standard library and no wall-clock access: every decision is driven by
explicit float timestamps (seconds) supplied by the caller.

- :class:`TokenBucket` refills ``rate`` tokens per second up to ``capacity``.
  A full bucket absorbs a burst of ``capacity`` requests; afterwards requests
  are admitted at the refill rate.
- :class:`SlidingWindowCounter` admits at most ``limit`` requests in any
  window of ``window_s`` seconds, counting admitted requests whose timestamp
  lies in the half-open interval ``(now - window_s, now]``.

Each limiter returns a :class:`Decision` per request. :func:`simulate` runs a
whole trace and returns a :class:`SimulationResult` with aggregate rejection
statistics. Invalid parameters and non-monotonic or non-finite timestamps raise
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
    "simulate",
]


@dataclass(frozen=True)
class Decision:
    """Outcome of one request at ``timestamp``.

    ``retry_after_s`` is 0.0 when allowed, otherwise the seconds until the
    request would be admitted. ``remaining`` is the whole number of requests
    (tokens or window slots) still available after the decision.
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions plus aggregate statistics for one trace."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    denied: int
    rejection_rate: float


def _finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def _positive(value: object, name: str) -> float:
    number = _finite(value, name)
    if number <= 0.0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return number


def _timestamp(value: object, previous: float | None) -> float:
    now = _finite(value, "timestamp")
    if previous is not None and now < previous:
        raise ValueError(
            f"timestamps must be non-decreasing: {now!r} follows {previous!r}"
        )
    return now


class TokenBucket:
    """Token bucket starting full at ``start_s``.

    Each request consumes ``cost`` tokens (default 1). Tokens refill
    continuously at ``rate`` per second and never exceed ``capacity``.
    """

    def __init__(self, rate: float, capacity: float, start_s: float = 0.0) -> None:
        self.rate = _positive(rate, "rate")
        self.capacity = _positive(capacity, "capacity")
        self._tokens = self.capacity
        self._last = _finite(start_s, "start_s")

    @property
    def tokens(self) -> float:
        """Tokens available as of the last processed request."""
        return self._tokens

    def _refill(self, now: float) -> None:
        elapsed = now - self._last
        self._tokens = min(self.capacity, self._tokens + elapsed * self.rate)
        self._last = now

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Process one request at ``timestamp`` costing ``cost`` tokens."""
        now = _timestamp(timestamp, self._last)
        needed = _positive(cost, "cost")
        if needed > self.capacity:
            raise ValueError(
                f"cost {cost!r} exceeds bucket capacity {self.capacity!r}"
            )
        self._previous = now
        self._refill(now)
        if self._tokens >= needed:
            self._tokens -= needed
            return Decision(now, True, 0.0, self._tokens)
        retry = (needed - self._tokens) / self.rate
        return Decision(now, False, retry, self._tokens)


class SlidingWindowCounter:
    """Admit at most ``limit`` requests in any ``window_s``-second window.

    Only admitted requests occupy window slots. A request at ``now`` sees the
    admitted timestamps in ``(now - window_s, now]``; when that count reaches
    ``limit`` the request is denied and ``retry_after_s`` is the time until the
    oldest of those timestamps leaves the window.
    """

    def __init__(self, limit: int, window_s: float) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError(f"limit must be an integer, got {limit!r}")
        if limit <= 0:
            raise ValueError(f"limit must be positive, got {limit!r}")
        self.limit = limit
        self.window_s = _positive(window_s, "window_s")
        self._admitted: deque[float] = deque()
        self._last: float | None = None

    def _expire(self, now: float) -> None:
        cutoff = now - self.window_s
        while self._admitted and self._admitted[0] <= cutoff:
            self._admitted.popleft()

    @property
    def in_window(self) -> int:
        """Admitted requests counted as of the last processed request."""
        return len(self._admitted)

    def request(self, timestamp: float) -> Decision:
        """Process one request at ``timestamp``."""
        now = _timestamp(timestamp, self._last)
        self._last = now
        self._expire(now)
        if len(self._admitted) < self.limit:
            self._admitted.append(now)
            remaining = float(self.limit - len(self._admitted))
            return Decision(now, True, 0.0, remaining)
        retry = self._admitted[0] + self.window_s - now
        return Decision(now, False, retry, 0.0)


def simulate(
    limiter: TokenBucket | SlidingWindowCounter, timestamps: Iterable[float]
) -> SimulationResult:
    """Run ``timestamps`` through ``limiter`` and aggregate the decisions.

    Timestamps must be finite and non-decreasing; a violation raises
    :class:`ValueError`. An empty trace yields a zero rejection rate.
    """
    decisions = tuple(limiter.request(ts) for ts in timestamps)
    total = len(decisions)
    allowed = sum(1 for d in decisions if d.allowed)
    denied = total - allowed
    rate = denied / total if total else 0.0
    return SimulationResult(decisions, total, allowed, denied, rate)
