"""Deterministic rate-limit simulators for API quotas.

Pure standard library.  Two limiters are provided, both driven entirely by
explicit float timestamps (seconds); nothing reads the wall clock:

- :class:`TokenBucket`: holds up to ``capacity`` tokens, refilled continuously
  at ``rate`` tokens per second.  A request costing ``cost`` tokens is allowed
  when the bucket holds at least ``cost`` tokens.  Bursts up to ``capacity``
  are absorbed immediately.
- :class:`SlidingWindowCounter`: allows at most ``limit`` accepted requests in
  any window of ``window_s`` seconds.  An accepted request stops counting once
  its age reaches ``window_s``.

Every ``offer`` returns a :class:`Decision` with the allow/deny outcome, the
``retry_after_s`` until the request would be allowed (``0.0`` when allowed),
and the ``remaining`` capacity after the decision.  Denied requests do not
consume quota.

Timestamps must be finite real numbers and non-decreasing across calls on the
same limiter; a decreasing timestamp raises :class:`ValueError` and leaves the
limiter state unchanged.  Invalid parameters also raise :class:`ValueError`.

:func:`simulate_token_bucket` and :func:`simulate_sliding_window` replay a
whole trace of timestamps and return a :class:`SimulationReport` with the
per-request decisions and aggregate rejection statistics.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "Decision",
    "SimulationReport",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate_sliding_window",
    "simulate_token_bucket",
]


@dataclass(frozen=True)
class Decision:
    """Outcome of one request at ``timestamp``."""

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationReport:
    """Per-request decisions of a trace plus aggregate statistics."""

    decisions: tuple[Decision, ...]
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


def _real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def _positive(value: object, name: str) -> float:
    number = _real(value, name)
    if number <= 0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return number


def _timestamp(value: object) -> float:
    return _real(value, "timestamp")


class TokenBucket:
    """Token bucket with continuous refill, driven by explicit timestamps.

    The bucket starts full unless ``initial`` is given.  The first request
    anchors the refill clock, so no tokens accrue before the first timestamp.
    """

    def __init__(self, rate: float, capacity: float, initial: float | None = None) -> None:
        self.rate = _positive(rate, "rate")
        self.capacity = _positive(capacity, "capacity")
        if initial is None:
            self._tokens = self.capacity
        else:
            tokens = _real(initial, "initial")
            if not 0 <= tokens <= self.capacity:
                raise ValueError(f"initial must be within [0, capacity], got {initial!r}")
            self._tokens = tokens
        self._last: float | None = None

    @property
    def tokens(self) -> float:
        """Tokens currently held, as of the last processed timestamp."""
        return self._tokens

    def offer(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Decide one request of ``cost`` tokens arriving at ``timestamp``."""
        now = _timestamp(timestamp)
        if self._last is not None and now < self._last:
            raise ValueError(f"timestamp {now!r} is earlier than previous {self._last!r}")
        request_cost = _positive(cost, "cost")
        if request_cost > self.capacity:
            raise ValueError(f"cost {cost!r} exceeds capacity {self.capacity!r}")

        if self._last is None:
            self._last = now
        else:
            elapsed = now - self._last
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate)
            self._last = now

        if self._tokens >= request_cost:
            self._tokens -= request_cost
            return Decision(now, True, 0.0, self._tokens)
        deficit = request_cost - self._tokens
        return Decision(now, False, deficit / self.rate, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter allowing ``limit`` accepted requests per window.

    An accepted request at time ``t`` counts for requests with timestamps in
    ``[t, t + window_s)``.  Denied requests are not recorded.
    """

    def __init__(self, limit: int, window_s: float) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError(f"limit must be an integer, got {limit!r}")
        if limit < 1:
            raise ValueError(f"limit must be at least 1, got {limit!r}")
        self.limit = limit
        self.window_s = _positive(window_s, "window_s")
        self._events: deque[float] = deque()
        self._last: float | None = None

    def offer(self, timestamp: float) -> Decision:
        """Decide one request arriving at ``timestamp``."""
        now = _timestamp(timestamp)
        if self._last is not None and now < self._last:
            raise ValueError(f"timestamp {now!r} is earlier than previous {self._last!r}")
        self._last = now

        while self._events and now - self._events[0] >= self.window_s:
            self._events.popleft()

        if len(self._events) < self.limit:
            self._events.append(now)
            remaining = float(self.limit - len(self._events))
            return Decision(now, True, 0.0, remaining)
        retry_after = self._events[0] + self.window_s - now
        return Decision(now, False, retry_after, 0.0)


def _report(decisions: list[Decision]) -> SimulationReport:
    allowed = sum(1 for d in decisions if d.allowed)
    rejected = len(decisions) - allowed
    rate = rejected / len(decisions) if decisions else 0.0
    max_retry = max((d.retry_after_s for d in decisions if not d.allowed), default=0.0)
    return SimulationReport(tuple(decisions), allowed, rejected, rate, max_retry)


def simulate_token_bucket(
    timestamps: Iterable[float],
    *,
    rate: float,
    capacity: float,
    initial: float | None = None,
    cost: float = 1.0,
) -> SimulationReport:
    """Replay a trace of request timestamps through a :class:`TokenBucket`.

    Raises :class:`ValueError` on invalid parameters, non-finite timestamps or
    a timestamp that goes backwards.
    """
    bucket = TokenBucket(rate, capacity, initial)
    return _report([bucket.offer(ts, cost) for ts in timestamps])


def simulate_sliding_window(
    timestamps: Iterable[float], *, limit: int, window_s: float
) -> SimulationReport:
    """Replay a trace of request timestamps through a :class:`SlidingWindowCounter`.

    Raises :class:`ValueError` on invalid parameters, non-finite timestamps or
    a timestamp that goes backwards.
    """
    counter = SlidingWindowCounter(limit, window_s)
    return _report([counter.offer(ts) for ts in timestamps])
