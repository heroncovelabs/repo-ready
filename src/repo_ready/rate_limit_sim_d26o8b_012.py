"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven entirely by explicit float timestamps
(seconds) supplied by the caller.  No wall-clock time is ever read, so the same
trace always produces the same decisions.

* ``TokenBucket(rate_per_s, capacity)`` starts full, refills continuously at
  ``rate_per_s`` tokens per second and never holds more than ``capacity``.
* ``SlidingWindowCounter(limit, window_s)`` allows at most ``limit`` accepted
  requests in any half-open window ``(t - window_s, t]``.

``simulate(limiter, timestamps)`` replays a bursty trace and returns the
per-request ``Decision`` values together with aggregate ``RejectionStats``.

Invalid parameters, non-finite or non-numeric timestamps and timestamps that go
backwards raise ``ValueError``; the limiter state is never advanced on error.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request.

    ``retry_after_s`` is ``0.0`` for allowed requests and the number of seconds
    until the request would be admitted for denied ones.  ``remaining`` is the
    whole-or-fractional capacity left after the decision (tokens for a bucket,
    free slots for a window counter).
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class RejectionStats:
    """Aggregate counts for a simulated trace."""

    total: int
    allowed: int
    denied: int
    rejection_rate: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions plus aggregate statistics."""

    decisions: tuple[Decision, ...]
    stats: RejectionStats


class Limiter(Protocol):
    def try_acquire(self, timestamp: float) -> Decision: ...


def _check_positive(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a positive finite number")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be a positive finite number")
    return result


def _check_timestamp(value: object, previous: float | None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("timestamp must be a finite number")
    if previous is not None and result < previous:
        raise ValueError("timestamps must be monotonic non-decreasing")
    return result


class TokenBucket:
    """Token bucket that starts full and refills at ``rate_per_s``."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self._rate = _check_positive(rate_per_s, "rate_per_s")
        self._capacity = _check_positive(capacity, "capacity")
        self._tokens = self._capacity
        self._last: float | None = None

    @property
    def rate_per_s(self) -> float:
        return self._rate

    @property
    def capacity(self) -> float:
        return self._capacity

    def try_acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Attempt to take ``cost`` tokens at ``timestamp``."""
        cost_value = _check_positive(cost, "cost")
        if cost_value > self._capacity:
            raise ValueError("cost must not exceed capacity")
        now = _check_timestamp(timestamp, self._last)

        if self._last is None:
            tokens = self._capacity
        else:
            tokens = min(
                self._capacity, self._tokens + (now - self._last) * self._rate
            )
        self._last = now

        if tokens >= cost_value:
            self._tokens = tokens - cost_value
            return Decision(now, True, 0.0, self._tokens)

        self._tokens = tokens
        retry_after = (cost_value - tokens) / self._rate
        return Decision(now, False, retry_after, tokens)


class SlidingWindowCounter:
    """Allow at most ``limit`` accepted requests per ``window_s`` seconds."""

    def __init__(self, limit: int, window_s: float) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("limit must be a positive integer")
        self._limit = limit
        self._window = _check_positive(window_s, "window_s")
        self._accepted: deque[float] = deque()
        self._last: float | None = None

    @property
    def limit(self) -> int:
        return self._limit

    @property
    def window_s(self) -> float:
        return self._window

    def try_acquire(self, timestamp: float) -> Decision:
        """Attempt to admit one request at ``timestamp``."""
        now = _check_timestamp(timestamp, self._last)
        self._last = now

        cutoff = now - self._window
        while self._accepted and self._accepted[0] <= cutoff:
            self._accepted.popleft()

        if len(self._accepted) < self._limit:
            self._accepted.append(now)
            remaining = float(self._limit - len(self._accepted))
            return Decision(now, True, 0.0, remaining)

        retry_after = self._accepted[0] + self._window - now
        return Decision(now, False, retry_after, 0.0)


def simulate(limiter: Limiter, timestamps: Iterable[float]) -> SimulationResult:
    """Replay ``timestamps`` through ``limiter`` and aggregate the outcomes.

    Timestamps are validated as they are consumed; a non-monotonic or invalid
    timestamp raises ``ValueError``.
    """
    decisions = tuple(limiter.try_acquire(ts) for ts in timestamps)
    total = len(decisions)
    allowed = sum(1 for d in decisions if d.allowed)
    denied = total - allowed
    rate = denied / total if total else 0.0
    return SimulationResult(
        decisions=decisions,
        stats=RejectionStats(
            total=total, allowed=allowed, denied=denied, rejection_rate=rate
        ),
    )
