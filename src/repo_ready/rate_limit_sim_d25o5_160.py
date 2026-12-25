"""Deterministic rate-limit simulators for API quotas.

Pure standard library.  Two limiters are provided, both driven entirely by
explicit float timestamps (no wall-clock calls):

- :class:`TokenBucket`: holds up to ``capacity`` tokens, refilled continuously
  at ``rate`` tokens per second.  A request costing ``cost`` tokens is allowed
  when at least ``cost`` tokens are available; otherwise it is denied and the
  bucket is left unchanged.
- :class:`SlidingWindowCounter`: allows at most ``limit`` requests in any
  trailing window of ``window_s`` seconds.  Allowed request timestamps are kept
  so that the window is exact rather than approximated.

:func:`simulate_token_bucket` and :func:`simulate_sliding_window` replay a
monotonic trace of ``(timestamp, cost)`` pairs and return per-request
:class:`Decision` objects together with aggregate :class:`SimulationStats`.

Every ``retry_after_s`` is the time in seconds until the request would be
allowed, given the limiter state after the denial; it is ``0.0`` for allowed
requests.  Invalid parameters and malformed traces raise :class:`ValueError`
(fail-closed).
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

__all__ = [
    "Decision",
    "SimulationStats",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate_sliding_window",
    "simulate_token_bucket",
]


def _finite_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def _positive(value: object, name: str) -> float:
    number = _finite_number(value, name)
    if number <= 0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return number


def _timestamp(value: object, name: str = "timestamp") -> float:
    return _finite_number(value, name)


@dataclass(frozen=True)
class Decision:
    """Outcome for one request in a trace.

    ``remaining`` is the tokens left (token bucket) or the requests still
    allowed in the current window (sliding window) after this request.
    """

    timestamp: float
    cost: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationStats:
    """Aggregate counts for a simulated trace."""

    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


class TokenBucket:
    """Continuously refilled token bucket driven by explicit timestamps.

    The bucket starts full at ``start`` (default ``0.0``).  Timestamps passed
    to :meth:`request` must never decrease.
    """

    def __init__(self, rate: float, capacity: float, start: float = 0.0) -> None:
        self.rate = _positive(rate, "rate")
        self.capacity = _positive(capacity, "capacity")
        self._tokens = self.capacity
        self._last = _timestamp(start, "start")

    @property
    def tokens(self) -> float:
        """Tokens available as of the last processed timestamp."""
        return self._tokens

    @property
    def last_timestamp(self) -> float:
        """The most recent timestamp the bucket has seen."""
        return self._last

    def _refill(self, now: float) -> None:
        if now < self._last:
            raise ValueError(
                f"timestamp {now!r} is earlier than previous timestamp {self._last!r}"
            )
        elapsed = now - self._last
        self._tokens = min(self.capacity, self._tokens + elapsed * self.rate)
        self._last = now

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Process one request at ``timestamp`` costing ``cost`` tokens."""
        now = _timestamp(timestamp)
        amount = _positive(cost, "cost")
        if amount > self.capacity:
            raise ValueError(
                f"cost {cost!r} exceeds capacity {self.capacity!r}; it can never be allowed"
            )
        self._refill(now)
        if self._tokens + 1e-12 >= amount:
            self._tokens = max(0.0, self._tokens - amount)
            return Decision(now, amount, True, 0.0, self._tokens)
        wait = (amount - self._tokens) / self.rate
        return Decision(now, amount, False, wait, self._tokens)


class SlidingWindowCounter:
    """Exact sliding-window limiter: at most ``limit`` allowed requests in
    any trailing ``window_s`` seconds.

    A request at time ``t`` is in the window while ``t - window_s < ts``;
    an allowed request at ``ts`` stops counting once ``now >= ts + window_s``.
    Timestamps passed to :meth:`request` must never decrease.
    """

    def __init__(self, limit: int, window_s: float) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError(f"limit must be an integer, got {limit!r}")
        if limit <= 0:
            raise ValueError(f"limit must be positive, got {limit!r}")
        self.limit = limit
        self.window_s = _positive(window_s, "window_s")
        self._events: deque[float] = deque()
        self._last: float | None = None

    def _expire(self, now: float) -> None:
        if self._last is not None and now < self._last:
            raise ValueError(
                f"timestamp {now!r} is earlier than previous timestamp {self._last!r}"
            )
        self._last = now
        while self._events and self._events[0] + self.window_s <= now:
            self._events.popleft()

    def in_window(self, timestamp: float) -> int:
        """Number of allowed requests still inside the window at ``timestamp``."""
        now = _timestamp(timestamp)
        self._expire(now)
        return len(self._events)

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Process one request at ``timestamp``.

        ``cost`` must be ``1`` (each request counts once in a request-count window).
        """
        now = _timestamp(timestamp)
        if cost != 1:
            raise ValueError(f"sliding window counts requests; cost must be 1, got {cost!r}")
        self._expire(now)
        if len(self._events) < self.limit:
            self._events.append(now)
            remaining = float(self.limit - len(self._events))
            return Decision(now, 1.0, True, 0.0, remaining)
        # Denied: the oldest in-window allowed request must age out.
        wait = self._events[0] + self.window_s - now
        return Decision(now, 1.0, False, wait, 0.0)


def _check_trace(trace: Iterable[tuple[float, float]]) -> list[tuple[float, float]]:
    items: list[tuple[float, float]] = []
    previous: float | None = None
    for index, entry in enumerate(trace):
        if not isinstance(entry, Sequence) or isinstance(entry, str) or len(entry) != 2:
            raise ValueError(f"trace entry {index} must be a (timestamp, cost) pair")
        ts = _timestamp(entry[0], f"trace entry {index} timestamp")
        cost = _finite_number(entry[1], f"trace entry {index} cost")
        if previous is not None and ts < previous:
            raise ValueError(
                f"trace timestamps must be monotonic: {ts!r} follows {previous!r}"
            )
        previous = ts
        items.append((ts, cost))
    return items


def _stats(decisions: Sequence[Decision]) -> SimulationStats:
    total = len(decisions)
    allowed = sum(1 for d in decisions if d.allowed)
    rejected = total - allowed
    rate = rejected / total if total else 0.0
    max_wait = max((d.retry_after_s for d in decisions), default=0.0)
    return SimulationStats(total, allowed, rejected, rate, max_wait)


def simulate_token_bucket(
    trace: Iterable[tuple[float, float]], *, rate: float, capacity: float, start: float = 0.0
) -> tuple[list[Decision], SimulationStats]:
    """Replay ``trace`` of ``(timestamp, cost)`` pairs through a token bucket.

    Returns the per-request decisions and aggregate statistics.  Raises
    :class:`ValueError` for invalid parameters or a malformed or non-monotonic trace.
    """
    items = _check_trace(trace)
    bucket = TokenBucket(rate=rate, capacity=capacity, start=start)
    decisions = [bucket.request(ts, cost) for ts, cost in items]
    return decisions, _stats(decisions)


def simulate_sliding_window(
    trace: Iterable[tuple[float, float]], *, limit: int, window_s: float
) -> tuple[list[Decision], SimulationStats]:
    """Replay ``trace`` of ``(timestamp, cost)`` pairs through a sliding window.

    Each request counts once; ``cost`` in the trace must be ``1``.  Returns the
    per-request decisions and aggregate statistics.  Raises :class:`ValueError`
    for invalid parameters or a malformed or non-monotonic trace.
    """
    items = _check_trace(trace)
    counter = SlidingWindowCounter(limit=limit, window_s=window_s)
    decisions = [counter.request(ts, cost) for ts, cost in items]
    return decisions, _stats(decisions)
