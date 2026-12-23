"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven by explicit float timestamps so that
no wall-clock call is ever made:

* :class:`TokenBucket` starts full with ``capacity`` tokens and refills at
  ``rate`` tokens per second.  A request of ``cost`` tokens is allowed when the
  bucket holds at least that many tokens.  Bursts up to ``capacity`` are
  absorbed immediately.
* :class:`SlidingWindowCounter` allows at most ``limit`` requests in any
  trailing window of ``window_s`` seconds.  Accepted requests are recorded
  exactly, so the count is never approximated.

Every decision carries ``retry_after_s`` (zero when allowed, otherwise the
earliest delay after which the same request would be allowed) and the
``remaining`` quota.  :func:`simulate` replays a whole trace and aggregates
rejection statistics.

Invalid parameters, non-finite numbers, booleans, and timestamps that go
backwards all raise :class:`ValueError` (fail-closed).  Only the standard
library is used.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Iterable, Optional, Tuple, Union

__all__ = [
    "Decision",
    "RejectionStats",
    "SimulationResult",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate",
]

# Tolerance absorbing float error accumulated by repeated refills, so that
# e.g. 0.1 tokens/s refilled over 10 s counts as exactly one token.
_EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request at time ``time``."""

    time: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class RejectionStats:
    """Aggregate counts for a replayed trace."""

    total: int
    allowed: int
    denied: int
    rejection_rate: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions and aggregate stats for a replayed trace."""

    decisions: Tuple[Decision, ...]
    stats: RejectionStats


def _check_finite(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def _check_positive(name: str, value: object) -> float:
    number = _check_finite(name, value)
    if number <= 0:
        raise ValueError(f"{name} must be > 0, got {value!r}")
    return number


def _check_time(now: object, last: Optional[float]) -> float:
    number = _check_finite("timestamp", now)
    if last is not None and number < last:
        raise ValueError(
            f"timestamps must be non-decreasing: {number!r} < {last!r}"
        )
    return number


def _check_cost_int(cost: object, limit: int) -> int:
    if isinstance(cost, bool) or not isinstance(cost, int):
        raise ValueError(f"cost must be an integer, got {cost!r}")
    if cost < 1 or cost > limit:
        raise ValueError(f"cost must be between 1 and {limit}, got {cost!r}")
    return cost


class TokenBucket:
    """Token bucket that starts full and refills at ``rate`` tokens/second."""

    def __init__(self, rate: float, capacity: float) -> None:
        self.rate = _check_positive("rate", rate)
        self.capacity = _check_positive("capacity", capacity)
        self._tokens = self.capacity
        self._last: Optional[float] = None

    def try_acquire(self, now: float, cost: float = 1.0) -> Decision:
        """Attempt to take ``cost`` tokens at time ``now``."""
        now = _check_time(now, self._last)
        cost = _check_positive("cost", cost)
        if cost > self.capacity:
            raise ValueError(
                f"cost {cost!r} exceeds capacity {self.capacity!r}"
            )

        elapsed = 0.0 if self._last is None else now - self._last
        tokens = min(self.capacity, self._tokens + elapsed * self.rate)
        self._last = now

        if tokens + _EPSILON >= cost:
            tokens = max(0.0, tokens - cost)
            self._tokens = tokens
            return Decision(now, True, 0.0, tokens)

        self._tokens = tokens
        retry_after = (cost - tokens) / self.rate
        return Decision(now, False, max(0.0, retry_after), tokens)


class SlidingWindowCounter:
    """Allow at most ``limit`` requests in any trailing ``window_s`` seconds."""

    def __init__(self, limit: int, window_s: float) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError(f"limit must be an integer >= 1, got {limit!r}")
        self.limit = limit
        self.window_s = _check_positive("window_s", window_s)
        self._events: deque = deque()
        self._last: Optional[float] = None

    def try_acquire(self, now: float, cost: int = 1) -> Decision:
        """Attempt to record ``cost`` requests at time ``now``."""
        now = _check_time(now, self._last)
        cost = _check_cost_int(cost, self.limit)

        events = self._events
        cutoff = now - self.window_s
        while events and events[0] <= cutoff:
            events.popleft()
        self._last = now

        count = len(events)
        if count + cost <= self.limit:
            events.extend([now] * cost)
            return Decision(now, True, 0.0, float(self.limit - len(events)))

        # The request fits once enough of the oldest events have expired.
        needed = count + cost - self.limit
        retry_after = events[needed - 1] + self.window_s - now
        return Decision(
            now, False, max(0.0, retry_after), float(self.limit - count)
        )


def simulate(
    limiter: Union[TokenBucket, SlidingWindowCounter],
    trace: Iterable[float],
    cost: Union[int, float] = 1,
) -> SimulationResult:
    """Replay ``trace`` (non-decreasing timestamps) through ``limiter``.

    Every request costs ``cost``.  Any invalid timestamp aborts the whole
    replay with :class:`ValueError`; no partial result is returned.
    """
    decisions = []
    for now in trace:
        decisions.append(limiter.try_acquire(now, cost))

    total = len(decisions)
    allowed = sum(1 for d in decisions if d.allowed)
    denied = total - allowed
    stats = RejectionStats(
        total=total,
        allowed=allowed,
        denied=denied,
        rejection_rate=(denied / total) if total else 0.0,
    )
    return SimulationResult(decisions=tuple(decisions), stats=stats)
