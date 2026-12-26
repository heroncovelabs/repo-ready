"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven by explicit float timestamps (seconds)
supplied by the caller; no wall-clock calls are made and only the standard
library is used:

* ``TokenBucket(rate_per_s, capacity)`` refills at ``rate_per_s`` tokens per
  second up to ``capacity`` tokens.  Each request costs one token.
* ``SlidingWindowCounter(limit, window_s)`` keeps two fixed windows.  The
  estimated count at time ``t`` is ``previous * (1 - elapsed) + current``,
  where ``elapsed`` is the fraction of the current window already passed, and
  a request is admitted while ``estimate + 1 <= limit``.

Arithmetic on the timestamps and rates is exact: float inputs are converted
with ``fractions.Fraction`` so refills do not accumulate rounding error.  A
small tolerance (``EPSILON`` tokens/requests) absorbs decimal sums such as ten
refills of ``0.1`` that land one ulp short of a whole token.

When a request is denied, ``retry_after_s`` is the time until it would be
admitted, rounded up to a float and nudged upward until ``now + retry_after_s``
(computed in float, as a caller would) is at or after the admission instant.
A denied request therefore never reports ``0.0`` and retrying after exactly
``retry_after_s`` is admitted.

``simulate_trace`` replays a non-decreasing timestamp trace and returns the
per-request decisions together with aggregate rejection statistics.  Invalid
parameters or non-monotonic traces raise ``ValueError`` (fail-closed).
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction

__all__ = [
    "EPSILON",
    "Decision",
    "TraceStats",
    "TraceResult",
    "TokenBucket",
    "SlidingWindowCounter",
    "simulate_trace",
]

# Tolerance (in tokens or requests) absorbing accumulated decimal rounding.
EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of one request at ``timestamp``."""

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class TraceStats:
    """Aggregate statistics for a replayed trace."""

    total: int
    allowed: int
    denied: int
    rejection_rate: float


@dataclass(frozen=True)
class TraceResult:
    """Per-request decisions plus aggregate statistics."""

    decisions: tuple[Decision, ...]
    stats: TraceStats


def _check_number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _check_positive(name: str, value: object) -> float:
    result = _check_number(name, value)
    if result <= 0:
        raise ValueError(f"{name} must be positive")
    return result


def _check_timestamp(value: object) -> float:
    return _check_number("timestamp", value)


def _ceil_float(x: Fraction) -> float:
    """Smallest float that is >= the exact rational ``x``."""
    result = float(x)
    if Fraction(result) < x:
        result = math.nextafter(result, math.inf)
    return result


def _retry_after(now: float, target: Fraction) -> float:
    """Wait (float seconds) so that ``now + wait`` in float is >= ``target``."""
    wait = _ceil_float(target - Fraction(now))
    # Step by the ulp of the sum: nudging ``wait`` by its own ulp can leave
    # ``now + wait`` unchanged when timestamps are large.
    while Fraction(now + wait) < target:
        wait += math.ulp(now + wait)
    return wait


class TokenBucket:
    """Token bucket with exact refill arithmetic over explicit timestamps."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self._rate = Fraction(_check_positive("rate_per_s", rate_per_s))
        cap = _check_positive("capacity", capacity)
        if cap < 1:
            raise ValueError("capacity must be at least 1 token")
        self._capacity = Fraction(cap)
        self._tokens = self._capacity
        self._last: Fraction | None = None

    @property
    def tokens(self) -> float:
        """Tokens available as of the last processed timestamp."""
        return max(0.0, float(self._tokens))

    def _refill(self, now: float) -> None:
        exact = Fraction(now)
        if self._last is None:
            self._last = exact
            return
        if exact < self._last:
            raise ValueError("timestamps must be non-decreasing")
        self._tokens = min(
            self._capacity, self._tokens + (exact - self._last) * self._rate
        )
        self._last = exact

    def try_acquire(self, timestamp: float) -> Decision:
        """Attempt to take one token at ``timestamp``."""
        now = _check_timestamp(timestamp)
        self._refill(now)
        if self._tokens + Fraction(EPSILON) >= 1:
            self._tokens -= 1
            return Decision(now, True, 0.0, self.tokens)
        target = self._last + (1 - Fraction(EPSILON) - self._tokens) / self._rate
        return Decision(now, False, _retry_after(now, target), self.tokens)


class SlidingWindowCounter:
    """Sliding-window counter over two fixed windows of ``window_s`` seconds."""

    def __init__(self, limit: int, window_s: float) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError("limit must be an integer")
        if limit < 1:
            raise ValueError("limit must be at least 1")
        self._limit = limit
        self._window = Fraction(_check_positive("window_s", window_s))
        self._index: int | None = None
        self._prev = 0
        self._curr = 0
        self._last: Fraction | None = None

    def _advance(self, now: float) -> Fraction:
        exact = Fraction(now)
        if self._last is not None and exact < self._last:
            raise ValueError("timestamps must be non-decreasing")
        index = math.floor(exact / self._window)
        if self._index is None:
            self._index = index
        elif index > self._index:
            self._prev = self._curr if index == self._index + 1 else 0
            self._curr = 0
            self._index = index
        self._last = exact
        return exact

    def _offset(self, exact: Fraction) -> Fraction:
        return exact / self._window - self._index

    def _estimate(self, exact: Fraction) -> Fraction:
        return self._prev * (1 - self._offset(exact)) + self._curr

    @property
    def count(self) -> int:
        """Requests admitted in the current window."""
        return self._curr

    def try_acquire(self, timestamp: float) -> Decision:
        """Attempt to admit one request at ``timestamp``."""
        now = _check_timestamp(timestamp)
        exact = self._advance(now)
        epsilon = Fraction(EPSILON)
        need = self._limit - 1 + epsilon  # admit while estimate <= need
        estimate = self._estimate(exact)
        if estimate <= need:
            self._curr += 1
            remaining = max(0.0, float(self._limit - self._estimate(exact)))
            return Decision(now, True, 0.0, remaining)

        target = self._retry_target(need)
        remaining = max(0.0, float(self._limit - estimate))
        return Decision(now, False, _retry_after(now, target), remaining)

    def _retry_target(self, need: Fraction) -> Fraction:
        """Earliest exact time at which the estimate drops to ``need``."""
        window = self._window
        index = self._index
        # Remainder of the current window: estimate falls linearly while the
        # previous window still contributes.
        if self._prev > 0 and self._curr <= need:
            offset = 1 - (need - self._curr) / self._prev
            if offset < 1:
                return (index + offset) * window
        # Next window: the current count becomes the previous one.
        if self._curr <= need:
            return (index + 1) * window
        offset = 1 - need / self._curr
        if offset < 1:
            return (index + 1 + offset) * window
        # Otherwise the previous window has fully expired by the start of
        # the window after next.
        return (index + 2) * window


def simulate_trace(
    limiter: TokenBucket | SlidingWindowCounter,
    timestamps: Iterable[float],
) -> TraceResult:
    """Replay a non-decreasing trace of request timestamps through ``limiter``.

    The whole trace is validated before any request is processed, so an
    invalid trace leaves the limiter untouched.
    """
    times = [_check_timestamp(t) for t in timestamps]
    for earlier, later in zip(times, times[1:]):
        if later < earlier:
            raise ValueError("trace timestamps must be non-decreasing")
    decisions = tuple(limiter.try_acquire(t) for t in times)
    allowed = sum(1 for d in decisions if d.allowed)
    total = len(decisions)
    denied = total - allowed
    stats = TraceStats(
        total=total,
        allowed=allowed,
        denied=denied,
        rejection_rate=(denied / total) if total else 0.0,
    )
    return TraceResult(decisions=decisions, stats=stats)
