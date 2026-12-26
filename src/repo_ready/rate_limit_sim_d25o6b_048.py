"""Deterministic token-bucket and sliding-window-counter rate-limit simulators.

Pure standard library.  Both limiters are driven by explicit float timestamps
(seconds on any monotonic clock chosen by the caller); no wall-clock call is
ever made, so the same trace always produces the same decisions.

- :class:`TokenBucket` starts full, refills continuously at ``rate_per_s`` up
  to ``capacity`` tokens and spends ``cost`` tokens per allowed request.  A
  full bucket absorbs a burst of up to ``capacity`` requests at once.
- :class:`SlidingWindowCounter` allows at most ``limit`` allowed requests in
  any window of ``window_s`` seconds.  An allowed request at time ``t`` stops
  counting once ``t - ts >= window_s``.  Denied requests are not recorded.

Every ``request`` returns a :class:`Decision` with the allow/deny outcome, the
seconds to wait before a retry would be allowed (``0.0`` when allowed), and
the tokens or slots remaining after the decision.

Invalid parameters, non-finite or non-numeric timestamps, and timestamps that
go backwards raise :class:`ValueError` (fail-closed).  :func:`simulate` runs a
whole trace and aggregates the rejection statistics.
"""

from __future__ import annotations

import math
import numbers
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass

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
    rejected: int
    rejection_rate: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions in trace order plus the aggregate statistics."""

    decisions: tuple[Decision, ...]
    stats: SimulationStats


def _finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def _positive(value: object, name: str) -> float:
    number = _finite(value, name)
    if number <= 0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return number


def _check_time(timestamp: object, last: float | None) -> float:
    now = _finite(timestamp, "timestamp")
    if last is not None and now < last:
        raise ValueError(f"timestamp {now!r} is earlier than previous timestamp {last!r}")
    return now


class TokenBucket:
    """Token bucket that starts full and refills at ``rate_per_s`` tokens per second."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _positive(rate_per_s, "rate_per_s")
        self.capacity = _positive(capacity, "capacity")
        self._tokens = self.capacity
        self._last: float | None = None

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Decide one request of ``cost`` tokens at ``timestamp``.

        Raises :class:`ValueError` when ``cost`` is not in ``(0, capacity]``
        or when ``timestamp`` is invalid or earlier than the previous request.
        """
        now = _check_time(timestamp, self._last)
        needed = _positive(cost, "cost")
        if needed > self.capacity:
            raise ValueError(f"cost {needed!r} exceeds capacity {self.capacity!r}")
        if self._last is not None:
            elapsed = now - self._last
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate_per_s)
        self._last = now
        if self._tokens >= needed:
            self._tokens -= needed
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (needed - self._tokens) / self.rate_per_s
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Allow at most ``limit`` requests in any ``window_s`` second window."""

    def __init__(self, limit: int, window_s: float) -> None:
        if isinstance(limit, bool) or not isinstance(limit, numbers.Integral):
            raise ValueError(f"limit must be an integer, got {limit!r}")
        if limit < 1:
            raise ValueError(f"limit must be at least 1, got {limit!r}")
        self.limit = int(limit)
        self.window_s = _positive(window_s, "window_s")
        self._allowed_at: deque[float] = deque()
        self._last: float | None = None

    def request(self, timestamp: float) -> Decision:
        """Decide one request at ``timestamp``.

        Raises :class:`ValueError` when ``timestamp`` is invalid or earlier
        than the previous request.
        """
        now = _check_time(timestamp, self._last)
        self._last = now
        while self._allowed_at and self._allowed_at[0] <= now - self.window_s:
            self._allowed_at.popleft()
        if len(self._allowed_at) < self.limit:
            self._allowed_at.append(now)
            return Decision(now, True, 0.0, float(self.limit - len(self._allowed_at)))
        retry_after = self._allowed_at[0] + self.window_s - now
        return Decision(now, False, retry_after, 0.0)


def simulate(limiter: TokenBucket | SlidingWindowCounter, timestamps: Iterable[float]) -> SimulationResult:
    """Run ``timestamps`` (non-decreasing request times) through ``limiter``.

    Returns the decisions in trace order and the aggregate statistics.  An
    empty trace yields zero counts and a rejection rate of ``0.0``.  Invalid
    or out-of-order timestamps raise :class:`ValueError`.
    """
    decisions = tuple(limiter.request(timestamp) for timestamp in timestamps)
    total = len(decisions)
    allowed = sum(1 for d in decisions if d.allowed)
    rejected = total - allowed
    rate = rejected / total if total else 0.0
    stats = SimulationStats(total=total, allowed=allowed, rejected=rejected, rejection_rate=rate)
    return SimulationResult(decisions=decisions, stats=stats)
