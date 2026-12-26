"""Deterministic rate-limit simulators: token bucket and sliding-window counter.

Both limiters are driven by explicit float timestamps (seconds); they never
read the wall clock and use only the standard library.

Arithmetic is exact.  Each float timestamp or rate is interpreted through its
shortest decimal representation (``repr``) and handled as a
:class:`fractions.Fraction`, so ten refills of ``0.1`` give exactly one token
and a retry computed as ``now + retry_after_s`` lands on the admission
boundary instead of missing it by the last float digit.  A small tolerance
(``EPS`` tokens) absorbs residual noise from accumulated float timestamps.

Retry-after is always strictly positive for a denied request, and a request
retried at ``now + retry_after_s`` (computed in float arithmetic) is admitted.

Invalid parameters (non-positive, non-finite or non-numeric rates, capacities,
limits, windows and costs) and non-monotonic timestamps raise ``ValueError``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Iterable, Optional, Tuple, Union

EPS = Fraction(1, 10**9)

Request = Union[float, Tuple[float, float]]


@dataclass(frozen=True)
class Decision:
    """Outcome of one request against a limiter."""

    timestamp: float
    cost: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class TraceStats:
    """Aggregate rejection statistics for a simulated trace."""

    total: int
    allowed: int
    denied: int
    rejection_rate: float
    decisions: Tuple[Decision, ...]


def _check_number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number")
    fvalue = float(value)
    if not math.isfinite(fvalue):
        raise ValueError(f"{name} must be finite")
    return fvalue


def _positive(name: str, value: object) -> float:
    fvalue = _check_number(name, value)
    if fvalue <= 0.0:
        raise ValueError(f"{name} must be positive")
    return fvalue


def _exact(value: float) -> Fraction:
    """Exact decimal value of a float, as used for all internal arithmetic."""
    return Fraction(repr(float(value)))


def _timestamp(value: object, last: Optional[float]) -> float:
    ts = _check_number("timestamp", value)
    if last is not None and ts < last:
        raise ValueError("timestamps must be monotonically non-decreasing")
    return ts


def _cost(value: object, maximum: float) -> Fraction:
    cost = _positive("cost", value)
    if cost > maximum:
        raise ValueError("cost exceeds the limiter capacity and can never be admitted")
    return _exact(cost)


def _retry_after(now: float, threshold: Fraction) -> float:
    """Smallest float retry delay r > 0 such that ``now + r`` is at or after ``threshold``.

    ``threshold`` must be strictly after ``now`` (exact value), which holds for
    every denied request.
    """
    target = float(threshold)
    while _exact(target) < threshold:
        target = math.nextafter(target, math.inf)
    delay = target - now
    if delay <= 0.0:
        delay = math.ulp(now) if now else math.nextafter(0.0, math.inf)
    while _exact(now + delay) < threshold:
        delay = math.nextafter(delay, math.inf)
    return delay


class TokenBucket:
    """Token bucket refilled at ``rate`` tokens/second up to ``capacity`` tokens."""

    def __init__(
        self,
        rate: float,
        capacity: float,
        initial_tokens: Optional[float] = None,
        start: float = 0.0,
    ) -> None:
        self.rate = _positive("rate", rate)
        self.capacity = _positive("capacity", capacity)
        start_ts = _check_number("start", start)
        if initial_tokens is None:
            initial_tokens = self.capacity
        initial = _check_number("initial_tokens", initial_tokens)
        if initial < 0.0 or initial > self.capacity:
            raise ValueError("initial_tokens must be between 0 and capacity")
        self._rate = _exact(self.rate)
        self._capacity = _exact(self.capacity)
        self._tokens = _exact(initial)
        self._last: Optional[float] = start_ts

    @property
    def last_timestamp(self) -> Optional[float]:
        return self._last

    def try_acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Refill up to ``timestamp`` and try to take ``cost`` tokens."""
        ts = _timestamp(timestamp, self._last)
        need = _cost(cost, self.capacity)
        elapsed = _exact(ts) - _exact(self._last) if self._last is not None else Fraction(0)
        self._tokens = min(self._capacity, self._tokens + self._rate * elapsed)
        self._last = ts
        if self._tokens + EPS >= need:
            self._tokens = max(Fraction(0), self._tokens - need)
            return Decision(ts, float(cost), True, 0.0, float(self._tokens))
        wait_until = _exact(ts) + (need - EPS - self._tokens) / self._rate
        retry = _retry_after(ts, wait_until)
        return Decision(ts, float(cost), False, retry, float(self._tokens))


class SlidingWindowCounter:
    """Sliding-window counter over fixed windows of ``window_s`` seconds.

    The estimate at time ``t`` is ``previous * overlap + current``, where
    ``overlap`` is the share of the previous window that still overlaps the
    sliding window.  A request of ``cost`` is admitted when the estimate plus
    ``cost`` stays within ``limit``.
    """

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        self._limit = _exact(self.limit)
        self._window = _exact(self.window_s)
        self._index: Optional[int] = None
        self._previous = Fraction(0)
        self._current = Fraction(0)
        self._last: Optional[float] = None

    @property
    def last_timestamp(self) -> Optional[float]:
        return self._last

    def _roll(self, index: int) -> None:
        if self._index is None or index > self._index + 1:
            self._previous = Fraction(0)
            self._current = Fraction(0)
        elif index == self._index + 1:
            self._previous = self._current
            self._current = Fraction(0)
        self._index = index

    def _estimate(self, offset: Fraction) -> Fraction:
        """Estimate at ``offset`` (fraction of the current window, in [0, 1))."""
        return self._previous * (1 - offset) + self._current

    def try_acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        ts = _timestamp(timestamp, self._last)
        need = _cost(cost, self.limit)
        now = _exact(ts)
        index = math.floor(now / self._window)
        self._roll(index)
        self._last = ts
        start = index * self._window
        offset = (now - start) / self._window
        target = self._limit - need + EPS  # estimate must stay at or below this
        estimate = self._estimate(offset)
        if estimate <= target:
            self._current += need
            after = self._estimate(offset)
            return Decision(ts, float(cost), True, 0.0, float(max(Fraction(0), self._limit - after)))
        # Denied: find the first time the estimate drops to `target`.
        if self._current <= target:
            wait_until = start + self._window * (1 - (target - self._current) / self._previous)
        else:
            # Estimate is continuous at window boundaries and only falls inside a window.
            next_start = start + self._window
            wait_until = next_start + self._window * (1 - target / self._current)
        retry = _retry_after(ts, wait_until)
        return Decision(ts, float(cost), False, retry, float(max(Fraction(0), self._limit - estimate)))


def simulate_trace(limiter: Union[TokenBucket, SlidingWindowCounter], requests: Iterable[Request]) -> TraceStats:
    """Replay a bursty trace through ``limiter`` and aggregate the outcomes.

    Each request is a float timestamp or a ``(timestamp, cost)`` pair.
    Timestamps must be non-decreasing.
    """
    decisions = []
    last: Optional[float] = None
    for item in requests:
        if isinstance(item, tuple):
            if len(item) != 2:
                raise ValueError("request tuples must be (timestamp, cost)")
            ts, cost = item
        else:
            ts, cost = item, 1.0
        ts_f = _timestamp(ts, last)
        last = ts_f
        decisions.append(limiter.try_acquire(ts_f, cost))
    total = len(decisions)
    allowed = sum(1 for d in decisions if d.allowed)
    denied = total - allowed
    rate = denied / total if total else 0.0
    return TraceStats(total, allowed, denied, rate, tuple(decisions))


__all__ = [
    "Decision",
    "SlidingWindowCounter",
    "TokenBucket",
    "TraceStats",
    "simulate_trace",
]
