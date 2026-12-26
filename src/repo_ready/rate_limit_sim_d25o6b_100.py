"""Deterministic rate-limit simulators: token bucket and sliding-window counter.

Pure standard library.  Every limiter is driven by explicit float timestamps
supplied by the caller (seconds on any monotonic scale); nothing reads the
wall clock, so the same trace always yields the same decisions.

- :class:`TokenBucket` holds up to ``capacity`` tokens, starts full and refills
  continuously at ``rate`` tokens per second.  A request costing ``cost`` tokens
  is allowed when that many tokens are available; otherwise it is denied and
  ``retry_after_s`` is the time until enough tokens will have accumulated.
- :class:`SlidingWindowCounter` allows at most ``limit`` allowed requests in any
  window of ``window_s`` seconds.  A request at time ``t`` counts only the
  allowed requests with timestamps strictly newer than ``t - window_s``.  A
  denied request is not recorded; ``retry_after_s`` is the time until the
  oldest counted request leaves the window.

:func:`simulate_token_bucket` and :func:`simulate_sliding_window` replay a
trace of request timestamps and return a :class:`SimulationResult` with one
:class:`Decision` per request plus aggregate rejection statistics.

Invalid parameters, non-finite or non-numeric timestamps, and timestamps that
go backwards raise :class:`ValueError`.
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


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``remaining`` is the tokens left in the bucket (token bucket) or the number
    of further allowed requests the window can take (sliding window), both
    measured after this request was decided.
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions and aggregate statistics for one trace."""

    decisions: tuple[Decision, ...]
    total: int
    allowed_count: int
    rejected_count: int
    rejection_rate: float


def _positive(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a positive number, got {value!r}")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return number


def _timestamp(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"timestamp must be a finite number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"timestamp must be a finite number, got {value!r}")
    return number


class TokenBucket:
    """Token bucket with continuous refill, driven by explicit timestamps."""

    def __init__(self, rate: float, capacity: float) -> None:
        """Create a bucket refilling ``rate`` tokens/s up to ``capacity`` tokens.

        Both must be positive finite numbers; the bucket starts full.
        """
        self.rate = _positive(rate, "rate")
        self.capacity = _positive(capacity, "capacity")
        self._tokens = self.capacity
        self._last: float | None = None

    @property
    def tokens(self) -> float:
        """Tokens available as of the most recent request."""
        return self._tokens

    def offer(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Decide one request of ``cost`` tokens arriving at ``timestamp``.

        Raises :class:`ValueError` for a non-finite timestamp, a timestamp
        earlier than the previous request, or a cost that is not positive and
        finite or that exceeds ``capacity`` (it could never be allowed).
        """
        now = _timestamp(timestamp)
        if self._last is not None and now < self._last:
            raise ValueError(
                f"timestamp {now!r} is earlier than previous timestamp {self._last!r}"
            )
        need = _positive(cost, "cost")
        if need > self.capacity:
            raise ValueError(f"cost {cost!r} exceeds bucket capacity {self.capacity!r}")
        if self._last is not None:
            elapsed = now - self._last
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate)
        self._last = now
        if self._tokens >= need:
            self._tokens -= need
            return Decision(now, True, 0.0, self._tokens)
        retry = (need - self._tokens) / self.rate
        return Decision(now, False, retry, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter allowing ``limit`` requests per ``window_s`` seconds."""

    def __init__(self, limit: int, window_s: float) -> None:
        """Create a counter allowing ``limit`` (positive int) requests per window.

        ``window_s`` must be a positive finite number of seconds.
        """
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError(f"limit must be a positive integer, got {limit!r}")
        if limit <= 0:
            raise ValueError(f"limit must be a positive integer, got {limit!r}")
        self.limit = limit
        self.window_s = _positive(window_s, "window_s")
        self._allowed: deque[float] = deque()
        self._last: float | None = None

    def offer(self, timestamp: float) -> Decision:
        """Decide one request arriving at ``timestamp``.

        Raises :class:`ValueError` for a non-finite timestamp or a timestamp
        earlier than the previous request.
        """
        now = _timestamp(timestamp)
        if self._last is not None and now < self._last:
            raise ValueError(
                f"timestamp {now!r} is earlier than previous timestamp {self._last!r}"
            )
        self._last = now
        while self._allowed and now - self._allowed[0] >= self.window_s:
            self._allowed.popleft()
        if len(self._allowed) < self.limit:
            self._allowed.append(now)
            remaining = float(self.limit - len(self._allowed))
            return Decision(now, True, 0.0, remaining)
        retry = self._allowed[0] + self.window_s - now
        return Decision(now, False, retry, 0.0)


def _stats(decisions: list[Decision]) -> SimulationResult:
    total = len(decisions)
    allowed = sum(1 for d in decisions if d.allowed)
    rejected = total - allowed
    rate = rejected / total if total else 0.0
    return SimulationResult(tuple(decisions), total, allowed, rejected, rate)


def _check_trace(trace: Iterable[float]) -> list[float]:
    stamps = [_timestamp(t) for t in trace]
    for previous, current in zip(stamps, stamps[1:]):
        if current < previous:
            raise ValueError(
                f"trace is not monotonic: {current!r} follows {previous!r}"
            )
    return stamps


def simulate_token_bucket(
    trace: Iterable[float], *, rate: float, capacity: float
) -> SimulationResult:
    """Replay request timestamps ``trace`` (one token each) through a bucket.

    Raises :class:`ValueError` for invalid ``rate``/``capacity`` or a trace
    that is non-finite, non-numeric or not non-decreasing.
    """
    bucket = TokenBucket(rate, capacity)
    stamps = _check_trace(trace)
    return _stats([bucket.offer(t) for t in stamps])


def simulate_sliding_window(
    trace: Iterable[float], *, limit: int, window_s: float
) -> SimulationResult:
    """Replay request timestamps ``trace`` through a sliding-window counter.

    Raises :class:`ValueError` for invalid ``limit``/``window_s`` or a trace
    that is non-finite, non-numeric or not non-decreasing.
    """
    counter = SlidingWindowCounter(limit, window_s)
    stamps = _check_trace(trace)
    return _stats([counter.offer(t) for t in stamps])
