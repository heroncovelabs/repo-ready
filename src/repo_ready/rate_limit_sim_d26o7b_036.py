"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided:

* :class:`TokenBucket` refills continuously at ``rate_per_s`` tokens per
  second up to ``capacity`` tokens; each request costs one token.
* :class:`SlidingWindowCounter` admits at most ``limit`` requests per
  ``window_s`` seconds, estimated from two fixed windows: the admissions of
  the previous window weighted by the share that still overlaps the sliding
  window, plus the admissions of the current window.

Time is never read from the wall clock: every request carries an explicit
float timestamp, and timestamps must be finite and non-decreasing.

Exact arithmetic
----------------
Timestamps, rates and sizes are interpreted by their shortest decimal
representation (``repr``), so ``0.1`` means exactly one tenth and ten refills
of ``0.1`` tokens at rate 1 yield exactly one token.  All internal arithmetic
uses :class:`fractions.Fraction`, so admission decisions do not depend on
binary floating-point rounding.

When a request is denied, ``retry_after_s`` is the smallest float ``r`` such
that a request sent at ``timestamp + r`` (computed in float arithmetic) is
admitted.  It is therefore never ``0.0`` for a denied request, and a request
that returns exactly after ``retry_after_s`` is admitted.

Invalid parameters and non-monotonic or non-finite timestamps raise
:class:`ValueError` before any state is changed (fail-closed).
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction
from typing import Union

__all__ = [
    "Decision",
    "SlidingWindowCounter",
    "TokenBucket",
    "TraceResult",
    "simulate_trace",
]

_MAX_NUDGE = 1000


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``retry_after_s`` is ``0.0`` when allowed.  ``remaining`` is the number of
    tokens left (token bucket) or the estimated remaining admissions (sliding
    window) after this request was processed.
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class TraceResult:
    """Per-request decisions plus aggregate rejection statistics."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    denied: int
    rejection_rate: float


def _finite(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _positive(name: str, value: object) -> float:
    number = _finite(name, value)
    if number <= 0.0:
        raise ValueError(f"{name} must be positive")
    return number


def _at_least_one(name: str, value: object) -> float:
    number = _finite(name, value)
    if number < 1.0:
        raise ValueError(f"{name} must be at least 1 request")
    return number


def _exact(value: float) -> Fraction:
    """Exact rational value of the shortest decimal representation."""
    return Fraction(repr(value))


def _retry_after(now: float, needed: Fraction) -> float:
    """Smallest float delay ``r > 0`` with ``_exact(now + r) >= needed``.

    ``needed`` is the exact time at which the request becomes admissible and
    must be strictly later than ``now``.
    """
    candidate = float(needed)
    for _ in range(_MAX_NUDGE):
        if _exact(candidate) >= needed:
            break
        candidate = math.nextafter(candidate, math.inf)
    delay = candidate - now
    for _ in range(_MAX_NUDGE):
        if _exact(now + delay) >= needed:
            break
        candidate = math.nextafter(candidate, math.inf)
        delay = candidate - now
    return delay


class TokenBucket:
    """Token bucket refilled continuously at ``rate_per_s`` tokens/second.

    The bucket starts full at ``start_time``.  A request at time ``t`` is
    admitted when at least one whole token is available.
    """

    def __init__(self, rate_per_s: float, capacity: float, start_time: float = 0.0) -> None:
        self.rate_per_s = _positive("rate_per_s", rate_per_s)
        self.capacity = _at_least_one("capacity", capacity)
        start = _finite("start_time", start_time)
        self._rate = _exact(self.rate_per_s)
        self._capacity = _exact(self.capacity)
        self._tokens = self._capacity
        self._last = _exact(start)
        self._last_float = start

    @property
    def tokens(self) -> float:
        """Tokens available as of the last processed request."""
        return float(self._tokens)

    def request(self, timestamp: float) -> Decision:
        now_float = _finite("timestamp", timestamp)
        now = _exact(now_float)
        if now < self._last:
            raise ValueError("timestamp must be non-decreasing")
        self._tokens = min(self._capacity, self._tokens + self._rate * (now - self._last))
        self._last = now
        if self._tokens >= 1:
            self._tokens -= 1
            return Decision(now_float, True, 0.0, float(self._tokens))
        ready_at = now + (1 - self._tokens) / self._rate
        retry = _retry_after(now_float, ready_at)
        return Decision(now_float, False, retry, float(self._tokens))


class SlidingWindowCounter:
    """Approximate sliding-window limiter built from two fixed windows.

    At most ``limit`` requests are admitted per ``window_s`` seconds.  For a
    request at ``t`` in window ``[s, s + window_s)`` the estimated usage is
    ``previous * (1 - (t - s) / window_s) + current``, where ``previous`` and
    ``current`` count admissions in the preceding and current fixed windows.
    A request is admitted when the estimate plus one does not exceed ``limit``.
    """

    def __init__(self, limit: float, window_s: float, start_time: float = 0.0) -> None:
        self.limit = _at_least_one("limit", limit)
        self.window_s = _positive("window_s", window_s)
        start = _finite("start_time", start_time)
        self._limit = _exact(self.limit)
        self._window = _exact(self.window_s)
        self._last = _exact(start)
        self._index = math.floor(self._last / self._window)
        self._previous = Fraction(0)
        self._current = Fraction(0)

    def request(self, timestamp: float) -> Decision:
        now_float = _finite("timestamp", timestamp)
        now = _exact(now_float)
        if now < self._last:
            raise ValueError("timestamp must be non-decreasing")
        self._last = now
        index = math.floor(now / self._window)
        if index > self._index:
            self._previous = self._current if index == self._index + 1 else Fraction(0)
            self._current = Fraction(0)
            self._index = index
        start = index * self._window
        elapsed = (now - start) / self._window
        estimate = self._previous * (1 - elapsed) + self._current
        if estimate + 1 <= self._limit:
            self._current += 1
            estimate += 1
            return Decision(now_float, True, 0.0, float(max(Fraction(0), self._limit - estimate)))
        ready_at = self._ready_at(index, start, elapsed)
        retry = _retry_after(now_float, ready_at)
        return Decision(now_float, False, retry, float(max(Fraction(0), self._limit - estimate)))

    def _ready_at(self, index: int, start: Fraction, elapsed: Fraction) -> Fraction:
        """Exact earliest time after now at which a request would be admitted.

        Assumes no further admissions, so the current window count is fixed.
        """
        previous, current, limit = self._previous, self._current, self._limit
        if previous > 0:
            # Solve previous * (1 - x) + current + 1 <= limit for x in [0, 1).
            x = (previous - limit + current + 1) / previous
            if x < 1:
                return start + self._window * max(x, elapsed)
        # Otherwise the current window's admissions roll into "previous" at the
        # next window boundary, and the estimate decays within that window.
        next_start = start + self._window
        if current + 1 <= limit:
            return next_start
        y = (current - limit + 1) / current
        return next_start + self._window * y


Limiter = Union[TokenBucket, SlidingWindowCounter]


def simulate_trace(limiter: Limiter, timestamps: Iterable[float]) -> TraceResult:
    """Feed a whole request trace through ``limiter`` and collect statistics.

    The trace is validated completely (finite, non-decreasing timestamps)
    before any request is processed.
    """
    times = [_finite("timestamp", t) for t in timestamps]
    for earlier, later in zip(times, times[1:]):
        if later < earlier:
            raise ValueError("timestamps must be non-decreasing")
    decisions = tuple(limiter.request(t) for t in times)
    allowed = sum(1 for d in decisions if d.allowed)
    total = len(decisions)
    denied = total - allowed
    rate = denied / total if total else 0.0
    return TraceResult(decisions, total, allowed, denied, rate)
