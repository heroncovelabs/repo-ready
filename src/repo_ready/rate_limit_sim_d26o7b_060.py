"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven by explicit float timestamps (seconds)
supplied by the caller.  No wall-clock function is ever called and only the
standard library is used.

``TokenBucket(rate_per_s, capacity, start_s=0.0)``
    Starts full.  Refills continuously at ``rate_per_s`` tokens per second up to
    ``capacity`` tokens.  Each request consumes one token.

``SlidingWindowCounter(limit, window_s, start_s=0.0)``
    Keeps two fixed windows.  The estimate for a request at time ``t`` is
    ``previous_count * overlap + current_count`` where ``overlap`` is the share
    of the previous window that still lies inside the sliding window.  A request
    is admitted when ``estimate + 1 <= limit``.

Precision
---------
Internal state is kept as exact :class:`fractions.Fraction` values converted
from the float inputs, so refills do not drift.  Admission tolerates a residue
of ``EPSILON`` (one part in 10**9) so that, for example, ten refills of 0.1
tokens add up to one whole token.  ``retry_after_s`` is computed from the same
exact arithmetic and then nudged upward, by one float ulp at a time if needed,
until ``now + retry_after_s`` (evaluated in float arithmetic, as a caller would)
is at or after the instant at which the request becomes admissible.  Therefore
a request that returns after exactly ``retry_after_s`` is admitted, and a denied
request always reports a strictly positive wait.

Validation
----------
Invalid parameters, non-finite or non-numeric values, and timestamps that move
backwards raise :class:`ValueError` (fail-closed).  Booleans are rejected.

Traces
------
:func:`simulate` runs a limiter over a bursty trace of timestamps and returns
per-request :class:`Decision` records together with aggregate
:class:`RejectionStats`.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction
from typing import List, Tuple

__all__ = [
    "Decision",
    "RejectionStats",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate",
]

EPSILON = Fraction(1, 10**9)


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``retry_after_s`` is ``0.0`` for allowed requests and a strictly positive
    number of seconds for denied ones.  ``remaining`` is the number of whole
    requests (token bucket: tokens; sliding window: ``limit - estimate``) still
    available right after this decision, clamped at zero.
    """

    time_s: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class RejectionStats:
    """Aggregate statistics for a simulated trace."""

    total: int
    allowed: int
    denied: int
    rejection_rate: float


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


def _finite_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite real number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite real number")
    return result


def _positive_float(value: object, name: str) -> float:
    result = _finite_float(value, name)
    if result <= 0.0:
        raise ValueError(f"{name} must be positive")
    return result


def _timestamp(value: object, name: str = "timestamp") -> float:
    result = _finite_float(value, name)
    if result < 0.0:
        raise ValueError(f"{name} must be non-negative")
    return result


def _next_admissible_retry(now: Fraction, moment: Fraction, retry: float) -> float:
    """Return a float retry so that ``now + retry`` (float) is at or after ``moment``."""
    now_f = float(now)
    arrival = now_f + max(retry, 0.0)
    while Fraction(arrival) < moment:
        arrival = math.nextafter(arrival, math.inf)
    retry = arrival - now_f
    while now_f + retry < arrival:
        retry = math.nextafter(retry, math.inf)
    return retry


# ---------------------------------------------------------------------------
# Token bucket
# ---------------------------------------------------------------------------


class TokenBucket:
    """Continuous-refill token bucket with exact internal arithmetic."""

    def __init__(self, rate_per_s: float, capacity: float, start_s: float = 0.0) -> None:
        self._rate = Fraction(_positive_float(rate_per_s, "rate_per_s"))
        cap = _positive_float(capacity, "capacity")
        if cap < 1.0:
            raise ValueError("capacity must be at least 1 token")
        self._capacity = Fraction(cap)
        self._last = Fraction(_timestamp(start_s, "start_s"))
        self._tokens = self._capacity

    @property
    def rate_per_s(self) -> float:
        return float(self._rate)

    @property
    def capacity(self) -> float:
        return float(self._capacity)

    def _refill(self, now: Fraction) -> None:
        if now < self._last:
            raise ValueError("timestamps must be monotonic non-decreasing")
        if now > self._last:
            self._tokens = min(self._capacity, self._tokens + self._rate * (now - self._last))
            self._last = now

    def try_acquire(self, timestamp: float) -> Decision:
        """Attempt to take one token at ``timestamp`` (seconds)."""
        now = Fraction(_timestamp(timestamp))
        self._refill(now)
        threshold = 1 - EPSILON
        if self._tokens >= threshold:
            self._tokens = max(Fraction(0), self._tokens - 1)
            return Decision(float(now), True, 0.0, float(self._tokens))
        moment = now + (threshold - self._tokens) / self._rate
        retry = _next_admissible_retry(now, moment, float(moment - now))
        return Decision(float(now), False, retry, float(self._tokens))


# ---------------------------------------------------------------------------
# Sliding window counter
# ---------------------------------------------------------------------------


class SlidingWindowCounter:
    """Two-fixed-window sliding counter with exact internal arithmetic."""

    def __init__(self, limit: int, window_s: float, start_s: float = 0.0) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError("limit must be a positive integer")
        if limit < 1:
            raise ValueError("limit must be a positive integer")
        self._limit = limit
        self._window = Fraction(_positive_float(window_s, "window_s"))
        start = Fraction(_timestamp(start_s, "start_s"))
        self._index = math.floor(start / self._window)
        self._prev = 0
        self._cur = 0
        self._last = start

    @property
    def limit(self) -> int:
        return self._limit

    @property
    def window_s(self) -> float:
        return float(self._window)

    def _advance(self, now: Fraction) -> None:
        if now < self._last:
            raise ValueError("timestamps must be monotonic non-decreasing")
        self._last = now
        index = math.floor(now / self._window)
        if index == self._index + 1:
            self._prev, self._cur = self._cur, 0
        elif index > self._index + 1:
            self._prev, self._cur = 0, 0
        self._index = index

    def _estimate_at(self, now: Fraction, prev: int, cur: int, index: int) -> Fraction:
        start = index * self._window
        overlap = 1 - (now - start) / self._window
        return prev * overlap + cur

    def _earliest_admissible(self, now: Fraction) -> Fraction:
        """Earliest instant >= now at which one more request fits (exact)."""
        index, prev, cur = self._index, self._prev, self._cur
        limit_room = Fraction(self._limit) - 1 + EPSILON
        while True:
            start = index * self._window
            room = limit_room - cur
            if prev == 0:
                # estimate is constant (= cur) for this window
                if room >= 0:
                    return max(now, start)
            elif room >= 0:
                # need prev * (1 - f) <= room  ->  f >= 1 - room / prev
                f = 1 - room / prev
                if f < 1:
                    return max(now, start + f * self._window)
            # not admissible anywhere in this window: move to the next one
            prev, cur = cur, 0
            index += 1

    def try_acquire(self, timestamp: float) -> Decision:
        """Attempt one request at ``timestamp`` (seconds)."""
        now = Fraction(_timestamp(timestamp))
        self._advance(now)
        estimate = self._estimate_at(now, self._prev, self._cur, self._index)
        remaining = max(0.0, float(self._limit - estimate))
        if estimate + 1 <= self._limit + EPSILON:
            self._cur += 1
            remaining = max(0.0, float(self._limit - self._estimate_at(now, self._prev, self._cur, self._index)))
            return Decision(float(now), True, 0.0, remaining)
        moment = self._earliest_admissible(now)
        retry = _next_admissible_retry(now, moment, float(moment - now))
        return Decision(float(now), False, retry, remaining)


# ---------------------------------------------------------------------------
# Trace simulation
# ---------------------------------------------------------------------------


def simulate(
    limiter: TokenBucket | SlidingWindowCounter,
    timestamps: Iterable[float],
) -> Tuple[List[Decision], RejectionStats]:
    """Replay a bursty trace of request timestamps through ``limiter``.

    Timestamps must be finite, non-negative and non-decreasing; otherwise a
    :class:`ValueError` is raised.  Returns the per-request decisions in trace
    order and aggregate rejection statistics.
    """
    decisions: List[Decision] = []
    previous = -math.inf
    for raw in timestamps:
        value = _timestamp(raw)
        if value < previous:
            raise ValueError("timestamps must be monotonic non-decreasing")
        previous = value
        decisions.append(limiter.try_acquire(value))
    total = len(decisions)
    allowed = sum(1 for d in decisions if d.allowed)
    denied = total - allowed
    rate = denied / total if total else 0.0
    return decisions, RejectionStats(total=total, allowed=allowed, denied=denied, rejection_rate=rate)
