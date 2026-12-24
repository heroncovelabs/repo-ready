"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven by explicit float timestamps (seconds)
supplied by the caller.  No wall-clock time is read, so every run is
reproducible:

* ``TokenBucket(rate, capacity)`` refills ``rate`` tokens per second up to
  ``capacity`` tokens.  It starts full, which lets a burst of up to
  ``capacity`` requests through immediately.
* ``SlidingWindowCounter(limit, window_s)`` allows at most ``limit`` requests
  in any window of ``window_s`` seconds ending at the request timestamp.

Each ``request`` call returns a ``Decision`` with the allow/deny outcome, the
``retry_after_s`` a client should wait before a denied request could succeed
(``0.0`` when allowed) and the ``remaining`` quota after the decision.
``simulate`` replays a whole trace of timestamps and aggregates rejection
statistics into a ``SimulationReport``.

Invalid parameters, non-finite or non-monotonic timestamps and invalid request
costs raise ``ValueError``.  Input values are never echoed into messages.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Union

Number = Union[int, float]

# Tolerance absorbing float rounding when comparing refilled token counts.
_EPS = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request."""

    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationReport:
    """Per-request decisions and aggregate rejection statistics."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    denied: int
    rejection_rate: float
    max_retry_after_s: float


def _check_finite_number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite number")
    return result


def _check_positive(name: str, value: object) -> float:
    result = _check_finite_number(name, value)
    if result <= 0.0:
        raise ValueError(f"{name} must be positive")
    return result


def _check_timestamp(value: object) -> float:
    return _check_finite_number("timestamp", value)


class TokenBucket:
    """Token-bucket limiter with explicit-timestamp refill."""

    def __init__(self, rate: Number, capacity: Number) -> None:
        self._rate = _check_positive("rate", rate)
        self._capacity = _check_positive("capacity", capacity)
        self._tokens = self._capacity
        self._last: float | None = None

    @property
    def rate(self) -> float:
        return self._rate

    @property
    def capacity(self) -> float:
        return self._capacity

    def request(self, timestamp: Number, cost: Number = 1.0) -> Decision:
        """Attempt to consume ``cost`` tokens at ``timestamp``."""
        ts = _check_timestamp(timestamp)
        request_cost = _check_positive("cost", cost)
        if request_cost > self._capacity:
            raise ValueError("cost must not exceed capacity")
        if self._last is not None:
            if ts < self._last:
                raise ValueError("timestamps must be non-decreasing")
            elapsed = ts - self._last
            self._tokens = min(self._capacity, self._tokens + elapsed * self._rate)
        self._last = ts

        if self._tokens + _EPS >= request_cost:
            self._tokens = max(0.0, self._tokens - request_cost)
            return Decision(allowed=True, retry_after_s=0.0, remaining=self._tokens)
        retry_after = (request_cost - self._tokens) / self._rate
        return Decision(allowed=False, retry_after_s=retry_after, remaining=self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter limiter over explicit timestamps.

    A request at time ``t`` is counted against the window ``(t - window_s, t]``.
    Only allowed requests are recorded.
    """

    def __init__(self, limit: int, window_s: Number) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("limit must be a positive integer")
        self._limit = limit
        self._window = _check_positive("window_s", window_s)
        self._events: deque[float] = deque()
        self._last: float | None = None

    @property
    def limit(self) -> int:
        return self._limit

    @property
    def window_s(self) -> float:
        return self._window

    def request(self, timestamp: Number) -> Decision:
        """Attempt one request at ``timestamp``."""
        ts = _check_timestamp(timestamp)
        if self._last is not None and ts < self._last:
            raise ValueError("timestamps must be non-decreasing")
        self._last = ts

        cutoff = ts - self._window
        while self._events and self._events[0] <= cutoff:
            self._events.popleft()

        if len(self._events) < self._limit:
            self._events.append(ts)
            return Decision(
                allowed=True,
                retry_after_s=0.0,
                remaining=float(self._limit - len(self._events)),
            )
        retry_after = self._events[0] + self._window - ts
        return Decision(allowed=False, retry_after_s=retry_after, remaining=0.0)


def simulate(limiter: Union[TokenBucket, SlidingWindowCounter], timestamps: Iterable[Number]) -> SimulationReport:
    """Replay a trace of request timestamps through ``limiter``.

    The whole trace is validated before any request is processed, so an
    invalid or non-monotonic trace raises ``ValueError`` without partial
    results.  Token buckets use the default cost of one token per request.
    """
    trace = [_check_timestamp(ts) for ts in timestamps]
    for earlier, later in zip(trace, trace[1:]):
        if later < earlier:
            raise ValueError("timestamps must be non-decreasing")

    decisions = tuple(limiter.request(ts) for ts in trace)
    total = len(decisions)
    allowed = sum(1 for d in decisions if d.allowed)
    denied = total - allowed
    rejection_rate = denied / total if total else 0.0
    max_retry = max((d.retry_after_s for d in decisions if not d.allowed), default=0.0)
    return SimulationReport(
        decisions=decisions,
        total=total,
        allowed=allowed,
        denied=denied,
        rejection_rate=rejection_rate,
        max_retry_after_s=max_retry,
    )
