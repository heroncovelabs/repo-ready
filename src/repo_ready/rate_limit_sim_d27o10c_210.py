"""Deterministic token-bucket and sliding-window-counter rate-limit simulators.

Both limiters are driven by explicit float timestamps supplied by the caller;
no wall-clock functions are ever called, so every run is reproducible.

``TokenBucket(rate_per_s, capacity)`` refills continuously at ``rate_per_s``
tokens per second up to ``capacity`` and spends ``cost`` tokens per allowed
request.  Bursts up to ``capacity`` are absorbed immediately.

``SlidingWindowCounter(limit, window_s)`` allows at most ``limit`` allowed
requests in any half-open window ``(now - window_s, now]``.  Denied requests
are not recorded.

Every ``try_acquire`` call returns a ``Decision`` with the allow/deny outcome,
``retry_after_s`` (0.0 when allowed, otherwise the seconds until the request
would be allowed) and ``remaining`` (tokens or slots left after the decision).
``simulate_trace`` replays a whole timestamp trace and aggregates rejection
statistics; ``bursty_trace`` builds deterministic bursty traces.

Invalid parameters, non-finite or non-monotonic timestamps raise ``ValueError``.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Deque, Optional, Tuple, Union

# Tolerance for floating-point token accumulation error.
_EPS = 1e-9


def _number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite number")
    return result


def _positive(name: str, value: object) -> float:
    result = _number(name, value)
    if result <= 0:
        raise ValueError(f"{name} must be positive")
    return result


def _timestamp(value: object, previous: Optional[float]) -> float:
    result = _number("timestamp", value)
    if previous is not None and result < previous:
        raise ValueError("timestamps must be monotonic non-decreasing")
    return result


@dataclass(frozen=True)
class Decision:
    """Outcome of one request at ``timestamp``."""

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


class TokenBucket:
    """Token bucket refilled at ``rate_per_s`` up to ``capacity`` tokens."""

    def __init__(
        self,
        rate_per_s: float,
        capacity: float,
        initial_tokens: Optional[float] = None,
        start_time: float = 0.0,
    ) -> None:
        self.rate = _positive("rate_per_s", rate_per_s)
        self.capacity = _positive("capacity", capacity)
        if initial_tokens is None:
            tokens = self.capacity
        else:
            tokens = _number("initial_tokens", initial_tokens)
            if tokens < 0 or tokens > self.capacity:
                raise ValueError("initial_tokens must be within [0, capacity]")
        self._tokens = tokens
        self._last = _timestamp(start_time, None)

    def try_acquire(self, now: float, cost: float = 1.0) -> Decision:
        cost = _positive("cost", cost)
        if cost > self.capacity:
            raise ValueError("cost must not exceed capacity")
        now = _timestamp(now, self._last)
        self._tokens = min(self.capacity, self._tokens + (now - self._last) * self.rate)
        self._last = now
        if self._tokens + _EPS >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Allows at most ``limit`` allowed requests per ``window_s`` seconds."""

    def __init__(self, limit: int, window_s: float) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("limit must be a positive integer")
        self.limit = limit
        self.window = _positive("window_s", window_s)
        self._events: Deque[float] = deque()
        self._last: Optional[float] = None

    def try_acquire(self, now: float) -> Decision:
        now = _timestamp(now, self._last)
        self._last = now
        cutoff = now - self.window
        while self._events and self._events[0] <= cutoff:
            self._events.popleft()
        if len(self._events) < self.limit:
            self._events.append(now)
            return Decision(now, True, 0.0, float(self.limit - len(self._events)))
        retry_after = self._events[0] + self.window - now
        return Decision(now, False, retry_after, 0.0)


@dataclass(frozen=True)
class TraceReport:
    """Per-request decisions and aggregate rejection statistics for a trace."""

    decisions: Tuple[Decision, ...]
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


def simulate_trace(
    limiter: Union[TokenBucket, SlidingWindowCounter], timestamps: Iterable[float]
) -> TraceReport:
    """Replay ``timestamps`` (validated up front) through ``limiter``."""
    times = list(timestamps)
    previous: Optional[float] = None
    for value in times:
        previous = _timestamp(value, previous)
    decisions = tuple(limiter.try_acquire(value) for value in times)
    rejected = sum(1 for d in decisions if not d.allowed)
    total = len(decisions)
    return TraceReport(
        decisions=decisions,
        allowed=total - rejected,
        rejected=rejected,
        rejection_rate=(rejected / total) if total else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )


def bursty_trace(
    burst_size: int,
    num_bursts: int,
    burst_interval_s: float,
    intra_gap_s: float = 0.0,
    start_s: float = 0.0,
) -> list:
    """Build ``num_bursts`` bursts of ``burst_size`` requests.

    Burst ``b`` starts at ``start_s + b * burst_interval_s`` and its requests
    are spaced ``intra_gap_s`` apart.  Bursts must not overlap.
    """
    for name, value in (("burst_size", burst_size), ("num_bursts", num_bursts)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    interval = _positive("burst_interval_s", burst_interval_s)
    gap = _number("intra_gap_s", intra_gap_s)
    if gap < 0:
        raise ValueError("intra_gap_s must be non-negative")
    start = _number("start_s", start_s)
    if (burst_size - 1) * gap > interval:
        raise ValueError("bursts must not overlap")
    trace = []
    for burst in range(num_bursts):
        base = start + burst * interval
        for i in range(burst_size):
            trace.append(base + i * gap)
    return trace
