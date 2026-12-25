"""Deterministic rate-limit simulators: token bucket and sliding-window counter.

Both limiters are driven by explicit float timestamps in seconds; they never
read the wall clock and use only the standard library.  Timestamps must be
finite and non-decreasing; rates, capacities, limits, windows and costs must
be finite and positive.  Invalid input raises ``ValueError`` before any state
is changed (fail-closed).

Arithmetic is exact: every float input is taken at its shortest round-trip
decimal representation (``repr``) and converted to ``fractions.Fraction``.  So
``0.1`` refilled ten times at rate ``1.0`` is exactly one token, and a request
retried after ``retry_after_s`` is admitted, even at large timestamps where
plain float arithmetic would miss by the last digit.

Each ``try_acquire`` returns a :class:`Decision`.  A denied decision carries a
strictly positive ``retry_after_s``: the smallest delay (as a float, rounded up
where needed) after which a request at ``timestamp + retry_after_s`` is admitted.

Traces are replayed with :func:`simulate`, which validates the whole trace
before touching the limiter and returns per-request decisions plus aggregate
:class:`RateLimitStats`.  :func:`bursty_trace` builds deterministic bursty
traces.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Union

__all__ = [
    "Decision",
    "RateLimitStats",
    "SimulationReport",
    "SlidingWindowCounter",
    "TokenBucket",
    "bursty_trace",
    "simulate",
]

_Number = Union[int, float]
_MAX_RETRY_ADJUST_STEPS = 16


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``remaining`` is the number of tokens (token bucket) or admissible requests
    (sliding window) left after the decision, never negative.
    """

    allowed: bool
    retry_after_s: float
    remaining: float
    timestamp_s: float


@dataclass(frozen=True)
class RateLimitStats:
    """Aggregate counts for a simulated trace."""

    total: int
    allowed: int
    denied: int
    rejection_rate: float


@dataclass(frozen=True)
class SimulationReport:
    """Per-request decisions and aggregate statistics for a trace."""

    decisions: tuple[Decision, ...]
    stats: RateLimitStats


def _exact(value: _Number) -> Fraction:
    """Exact rational value of a finite number, using its shortest decimal form."""
    if isinstance(value, int):
        return Fraction(value)
    return Fraction(repr(float(value)))


def _check_number(value: object, name: str) -> _Number:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def _positive(value: object, name: str) -> Fraction:
    number = _check_number(value, name)
    if number <= 0:
        raise ValueError(f"{name} must be positive")
    return _exact(number)


def _timestamp(value: object, name: str = "timestamp") -> float:
    return float(_check_number(value, name))


def _retry_after(now: float, target: Fraction) -> float:
    """Smallest float delay ``r > 0`` with ``exact(now + r) >= target``.

    The caller computes ``now + r`` in float arithmetic, so the candidate is
    nudged upward until the float timestamp that results is at or past the
    exact admit time.
    """
    delta = target - _exact(now)
    if delta <= 0:
        raise ValueError("target time must lie after the current timestamp")
    retry = max(float(delta), 5e-324)
    for _ in range(_MAX_RETRY_ADJUST_STEPS):
        if _exact(now + retry) >= target:
            return retry
        retry += max(math.ulp(now), math.ulp(retry))
    raise ArithmeticError("could not represent retry_after_s as a float")


class _Limiter:
    """Shared timestamp and cost validation for the simulators."""

    _last: Fraction

    def _validate(self, timestamp: object, cost: object, last: Fraction) -> tuple[float, Fraction, Fraction]:
        ts = _timestamp(timestamp)
        ts_q = _exact(ts)
        if ts_q < last:
            raise ValueError("timestamps must be non-decreasing")
        return ts, ts_q, self._validate_cost(cost)

    def _validate_cost(self, cost: object) -> Fraction:
        raise NotImplementedError

    def _check_request(self, timestamp: object, cost: object) -> tuple[float, Fraction, Fraction]:
        return self._validate(timestamp, cost, self._last)


class TokenBucket(_Limiter):
    """Token bucket refilled continuously at ``rate_per_s`` up to ``capacity``.

    The bucket starts full at ``start_s``.  A request of ``cost`` tokens is
    admitted when at least ``cost`` tokens are available; denied requests do not
    consume tokens.
    """

    def __init__(self, rate_per_s: _Number, capacity: _Number, start_s: _Number = 0.0) -> None:
        self._rate = _positive(rate_per_s, "rate_per_s")
        self._capacity = _positive(capacity, "capacity")
        start = _timestamp(start_s, "start_s")
        self._tokens = self._capacity
        self._last = _exact(start)

    def _validate_cost(self, cost: object) -> Fraction:
        cost_q = _positive(cost, "cost")
        if cost_q > self._capacity:
            raise ValueError("cost must not exceed capacity")
        return cost_q

    def _tokens_at(self, ts_q: Fraction) -> Fraction:
        refilled = self._tokens + (ts_q - self._last) * self._rate
        return min(self._capacity, refilled)

    def try_acquire(self, timestamp: _Number, cost: _Number = 1.0) -> Decision:
        """Admit or deny one request of ``cost`` tokens at ``timestamp``."""
        ts, ts_q, cost_q = self._check_request(timestamp, cost)
        tokens = self._tokens_at(ts_q)
        self._last = ts_q
        if tokens >= cost_q:
            self._tokens = tokens - cost_q
            return Decision(True, 0.0, float(self._tokens), ts)
        self._tokens = tokens
        admit_at = ts_q + (cost_q - tokens) / self._rate
        return Decision(False, _retry_after(ts, admit_at), float(tokens), ts)


class SlidingWindowCounter(_Limiter):
    """Sliding-window counter over fixed windows of ``window_s`` seconds.

    The estimate at time ``t`` is ``previous * (1 - elapsed_fraction) + current``
    where ``previous`` and ``current`` are the counts admitted in the previous
    and current fixed windows.  A request of ``cost`` is admitted when the
    estimate plus ``cost`` is at most ``limit``.
    """

    def __init__(self, limit: _Number, window_s: _Number, start_s: _Number = 0.0) -> None:
        self._limit = _positive(limit, "limit")
        self._window = _positive(window_s, "window_s")
        start = _timestamp(start_s, "start_s")
        self._last = _exact(start)
        self._index = math.floor(self._last / self._window)
        self._previous = Fraction(0)
        self._current = Fraction(0)

    def _validate_cost(self, cost: object) -> Fraction:
        cost_q = _positive(cost, "cost")
        if cost_q > self._limit:
            raise ValueError("cost must not exceed limit")
        return cost_q

    def try_acquire(self, timestamp: _Number, cost: _Number = 1.0) -> Decision:
        """Admit or deny one request of ``cost`` at ``timestamp``."""
        ts, ts_q, cost_q = self._check_request(timestamp, cost)
        index = math.floor(ts_q / self._window)
        if index > self._index:
            self._previous = self._current if index == self._index + 1 else Fraction(0)
            self._current = Fraction(0)
            self._index = index
        self._last = ts_q

        limit = self._limit
        prev, cur = self._previous, self._current
        offset = ts_q / self._window - self._index  # fraction of the current window elapsed
        estimate = prev * (1 - offset) + cur
        if estimate + cost_q <= limit:
            self._current = cur + cost_q
            after = prev * (1 - offset) + self._current
            return Decision(True, 0.0, float(max(Fraction(0), limit - after)), ts)

        # Denied: find the earliest instant at which the estimate fits.
        base = self._index
        if prev > 0 and cur + cost_q <= limit:
            # Still in this window; previous-window weight decays linearly.
            admit_window_pos = 1 - (limit - cost_q - cur) / prev
            admit_at = (base + admit_window_pos) * self._window
        else:
            # Current count alone is too high: wait until it becomes the previous
            # window's count and decays enough in the next window.
            next_pos = 1 - (limit - cost_q) / cur
            admit_at = (base + 1 + next_pos) * self._window
        return Decision(
            False,
            _retry_after(ts, admit_at),
            float(max(Fraction(0), limit - estimate)),
            ts,
        )


def simulate(limiter: _Limiter, requests: Iterable[object]) -> SimulationReport:
    """Replay a trace through ``limiter``.

    Each request is a timestamp (cost 1) or a ``(timestamp, cost)`` pair.  The
    whole trace is validated first; timestamps must be non-decreasing and not
    earlier than the limiter's current time.
    """
    prepared: list[tuple[_Number, _Number]] = []
    last = limiter._last
    for item in requests:
        if isinstance(item, (tuple, list)):
            if len(item) != 2:
                raise ValueError("requests must be timestamps or (timestamp, cost) pairs")
            timestamp, cost = item
        else:
            timestamp, cost = item, 1.0
        ts, ts_q, _ = limiter._validate(timestamp, cost, last)
        prepared.append((ts, cost))
        last = ts_q

    decisions = tuple(limiter.try_acquire(ts, cost) for ts, cost in prepared)
    total = len(decisions)
    allowed = sum(1 for d in decisions if d.allowed)
    denied = total - allowed
    stats = RateLimitStats(
        total=total,
        allowed=allowed,
        denied=denied,
        rejection_rate=(denied / total) if total else 0.0,
    )
    return SimulationReport(decisions=decisions, stats=stats)


def bursty_trace(
    start_s: _Number,
    bursts: int,
    burst_size: int,
    burst_gap_s: _Number,
    spacing_s: _Number = 0.0,
) -> Sequence[float]:
    """Deterministic trace of ``bursts`` bursts of ``burst_size`` requests.

    Burst ``b`` starts at ``start_s + b * burst_gap_s`` and its requests are
    ``spacing_s`` apart.  Requires ``burst_gap_s >= (burst_size - 1) * spacing_s``
    so the trace stays non-decreasing.
    """
    for value, name in ((bursts, "bursts"), (burst_size, "burst_size")):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    start = _timestamp(start_s, "start_s")
    gap = _positive(burst_gap_s, "burst_gap_s")
    spacing = _check_number(spacing_s, "spacing_s")
    if spacing < 0:
        raise ValueError("spacing_s must be non-negative")
    spacing_q = _exact(spacing)
    if gap < (burst_size - 1) * spacing_q:
        raise ValueError("burst_gap_s must cover the span of one burst")
    start_q = _exact(start)
    trace = []
    for b in range(bursts):
        base = start_q + b * gap
        for i in range(burst_size):
            trace.append(float(base + i * spacing_q))
    return tuple(trace)
