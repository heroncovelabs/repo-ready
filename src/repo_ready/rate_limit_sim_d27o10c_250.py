"""Deterministic rate-limit simulators for API quotas.

Both limiters are driven by explicit float timestamps supplied by the caller.
They never read the wall clock and only use the standard library.

- :class:`TokenBucket` refills ``rate`` tokens per second up to ``capacity``;
  a full bucket absorbs a burst of up to ``capacity`` requests.
- :class:`SlidingWindowCounter` allows at most ``limit`` requests in any
  window ``(t - window_s, t]``.

Invalid parameters, non-finite or non-monotonic timestamps raise ``ValueError``.
Rejected inputs leave the limiter state unchanged (fail-closed).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Iterable, Optional, Tuple, Union

Number = Union[int, float]

# Tolerance for float error in token refill arithmetic.
_EPS = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of one simulated request."""

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class RejectionStats:
    """Aggregate statistics over a simulated trace."""

    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions plus aggregate rejection statistics."""

    decisions: Tuple[Decision, ...]
    stats: RejectionStats


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _positive(name: str, value: object) -> float:
    if not _is_number(value):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    number = float(value)  # type: ignore[arg-type]
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be a finite positive number, got {value!r}")
    return number


def _timestamp(value: object, previous: Optional[float]) -> float:
    if not _is_number(value):
        raise ValueError(f"timestamp must be a real number, got {value!r}")
    number = float(value)  # type: ignore[arg-type]
    if not math.isfinite(number):
        raise ValueError(f"timestamp must be finite, got {value!r}")
    if previous is not None and number < previous:
        raise ValueError(
            f"timestamp {number!r} is earlier than previous timestamp {previous!r}"
        )
    return number


class TokenBucket:
    """Token bucket that starts full and refills continuously at ``rate``/s."""

    def __init__(self, rate: Number, capacity: Number) -> None:
        self.rate = _positive("rate", rate)
        self.capacity = _positive("capacity", capacity)
        self._tokens = self.capacity
        self._last: Optional[float] = None

    def request(self, timestamp: Number, cost: Number = 1) -> Decision:
        """Process one request at ``timestamp`` consuming ``cost`` tokens."""
        now = _timestamp(timestamp, self._last)
        needed = _positive("cost", cost)
        if needed > self.capacity:
            raise ValueError(
                f"cost {needed!r} exceeds capacity {self.capacity!r}"
            )
        if self._last is not None:
            elapsed = now - self._last
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate)
        self._last = now

        if self._tokens + _EPS >= needed:
            self._tokens = max(0.0, self._tokens - needed)
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (needed - self._tokens) / self.rate
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Allows at most ``limit`` requests in any window of ``window_s`` seconds."""

    def __init__(self, limit: int, window_s: Number) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError(f"limit must be a positive integer, got {limit!r}")
        self.limit = limit
        self.window_s = _positive("window_s", window_s)
        self._events: deque = deque()  # timestamps of allowed requests
        self._last: Optional[float] = None

    def request(self, timestamp: Number) -> Decision:
        """Process one request at ``timestamp``."""
        now = _timestamp(timestamp, self._last)
        self._last = now

        events = self._events
        while events and now - events[0] >= self.window_s:
            events.popleft()

        if len(events) < self.limit:
            events.append(now)
            return Decision(now, True, 0.0, float(self.limit - len(events)))
        # Full window: the oldest allowed request must leave the window first.
        retry_after = events[0] + self.window_s - now
        return Decision(now, False, retry_after, 0.0)


def simulate_trace(
    limiter: Union[TokenBucket, SlidingWindowCounter],
    timestamps: Iterable[Number],
) -> SimulationResult:
    """Run a bursty trace of request timestamps through ``limiter``.

    The whole trace is validated (finite, non-decreasing, not earlier than the
    limiter's last request) before any request is processed.
    """
    stamps = list(timestamps)
    previous = limiter._last
    for raw in stamps:
        previous = _timestamp(raw, previous)

    decisions = tuple(limiter.request(t) for t in stamps)

    total = len(decisions)
    rejected = sum(1 for d in decisions if not d.allowed)
    stats = RejectionStats(
        total=total,
        allowed=total - rejected,
        rejected=rejected,
        rejection_rate=(rejected / total) if total else 0.0,
        max_retry_after_s=max(
            (d.retry_after_s for d in decisions if not d.allowed), default=0.0
        ),
    )
    return SimulationResult(decisions=decisions, stats=stats)
