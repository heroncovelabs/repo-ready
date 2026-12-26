"""Deterministic rate-limit simulators: token bucket and sliding-window counter.

Both limiters are driven entirely by explicit float timestamps (seconds); no
wall-clock is consulted. Arithmetic is exact: every float input is interpreted
through its shortest round-trip decimal representation (``repr``) and handled
as a :class:`fractions.Fraction`, so that e.g. ten refills of ``0.1`` add up to
exactly one token. A small tolerance, scaled to the floating-point resolution of
the timestamps, absorbs the rounding a caller introduces when it adds the
returned ``retry_after_s`` to a float clock. Denied requests never change state
and always report a strictly positive ``retry_after_s``.

Invalid parameters and non-monotonic traces fail closed with ``ValueError``.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from fractions import Fraction
from typing import Iterable, Optional, Protocol, Sequence

__all__ = [
    "Decision",
    "RateLimitStats",
    "SimulationResult",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate",
]

# Absolute tolerance (in tokens / requests) on top of the timestamp-resolution
# tolerance. Far below any meaningful quota step, far above decimal noise.
_BASE_TOLERANCE = Fraction(1, 10**9)
# Number of float ulps of timestamp resolution tolerated when a caller adds a
# returned retry delay to its own float clock.
_ULP_SLACK = 4


def _check_finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def _positive(value: object, name: str) -> Fraction:
    number = _check_finite(value, name)
    if number <= 0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return Fraction(repr(number))


def _exact_time(value: object, name: str = "timestamp") -> Fraction:
    return Fraction(repr(_check_finite(value, name)))


def _time_tolerance(timestamp: float) -> Fraction:
    """Tolerance (seconds) for float clock rounding around ``timestamp``."""
    return Fraction(math.ulp(abs(timestamp)) * _ULP_SLACK)


def _float_positive(value: Fraction) -> float:
    """Convert a strictly positive exact delay to float, never returning 0.0."""
    result = float(value)
    return result if result > 0.0 else sys.float_info.min


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request."""

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class RateLimitStats:
    """Aggregate rejection statistics for a simulated trace."""

    total: int
    allowed: int
    denied: int
    rejection_rate: float


@dataclass(frozen=True)
class SimulationResult:
    decisions: tuple[Decision, ...]
    stats: RateLimitStats


class _Limiter(Protocol):
    @property
    def last_timestamp(self) -> Optional[float]: ...

    def allow(self, timestamp: float) -> Decision: ...


class TokenBucket:
    """Token bucket holding up to ``capacity`` tokens, refilled at ``rate_per_s``.

    Each request costs one token. The bucket starts full at ``start_ts``.
    """

    def __init__(self, rate_per_s: float, capacity: float, start_ts: float = 0.0) -> None:
        self._rate = _positive(rate_per_s, "rate_per_s")
        self._capacity = _positive(capacity, "capacity")
        if self._capacity < 1:
            raise ValueError(f"capacity must be at least 1 token, got {capacity!r}")
        self._last = _exact_time(start_ts, "start_ts")
        self._last_float = float(start_ts)
        self._tokens = self._capacity

    @property
    def last_timestamp(self) -> Optional[float]:
        return self._last_float

    @property
    def tokens(self) -> float:
        return float(self._tokens)

    def allow(self, timestamp: float) -> Decision:
        now = _exact_time(timestamp)
        if now < self._last:
            raise ValueError(
                f"timestamp {timestamp!r} precedes last timestamp {self._last_float!r}"
            )
        tolerance = _BASE_TOLERANCE + self._rate * _time_tolerance(float(timestamp))
        self._tokens = min(self._capacity, self._tokens + (now - self._last) * self._rate)
        self._last = now
        self._last_float = float(timestamp)

        if self._tokens + tolerance >= 1:
            self._tokens = max(Fraction(0), self._tokens - 1)
            return Decision(float(timestamp), True, 0.0, float(self._tokens))

        deficit = 1 - self._tokens
        return Decision(
            float(timestamp),
            False,
            _float_positive(deficit / self._rate),
            float(self._tokens),
        )


class SlidingWindowCounter:
    """Sliding-window counter allowing ``limit`` requests per ``window_s`` seconds.

    The estimate at time ``t`` is ``previous * overlap + current`` where
    ``previous``/``current`` are the admitted counts of the previous and current
    fixed windows and ``overlap`` is the share of the previous window that still
    lies within the last ``window_s`` seconds.
    """

    def __init__(self, limit: int, window_s: float) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError(f"limit must be an integer, got {limit!r}")
        if limit < 1:
            raise ValueError(f"limit must be at least 1, got {limit!r}")
        self._limit = limit
        self._window = _positive(window_s, "window_s")
        self._index = 0
        self._current = 0
        self._previous = 0
        self._last: Optional[Fraction] = None
        self._last_float: Optional[float] = None

    @property
    def last_timestamp(self) -> Optional[float]:
        return self._last_float

    def _roll(self, now: Fraction) -> int:
        index = math.floor(now / self._window)
        if index == self._index + 1:
            self._previous, self._current = self._current, 0
        elif index > self._index + 1:
            self._previous, self._current = 0, 0
        self._index = index
        return index

    def _estimate(self, now: Fraction) -> Fraction:
        start = self._index * self._window
        overlap = 1 - (now - start) / self._window
        return self._previous * overlap + self._current

    def _retry_delay(self, now: Fraction, timestamp: float) -> float:
        """Earliest delay after which one more request fits; state is not mutated."""
        start = self._index * self._window
        candidates: list[Fraction] = []
        headroom = self._limit - 1 - self._current
        if self._previous > 0 and headroom >= 0:
            fraction = 1 - Fraction(headroom, self._previous)
            candidates.append(start + fraction * self._window)
        # Next window: the current count becomes the previous one.
        if self._current + 1 <= self._limit:
            candidates.append(start + self._window)
        # Two windows ahead the previous count is zero, so one request always fits.
        candidates.append(start + 2 * self._window)
        target = min(candidates)
        if target < now:
            target = now
        return _float_positive(target - now)

    def allow(self, timestamp: float) -> Decision:
        now = _exact_time(timestamp)
        if self._last is not None and now < self._last:
            raise ValueError(
                f"timestamp {timestamp!r} precedes last timestamp {self._last_float!r}"
            )
        self._roll(now)
        tolerance = _BASE_TOLERANCE + self._previous * _time_tolerance(float(timestamp)) / self._window
        self._last = now
        self._last_float = float(timestamp)

        if self._estimate(now) + 1 <= self._limit + tolerance:
            self._current += 1
            remaining = max(Fraction(0), self._limit - self._estimate(now))
            return Decision(float(timestamp), True, 0.0, float(remaining))

        remaining = max(Fraction(0), self._limit - self._estimate(now))
        return Decision(
            float(timestamp),
            False,
            self._retry_delay(now, float(timestamp)),
            float(remaining),
        )


def simulate(limiter: _Limiter, timestamps: Iterable[float]) -> SimulationResult:
    """Replay a trace of request timestamps through ``limiter``.

    The whole trace is validated (finite, non-decreasing, not earlier than the
    limiter's last timestamp) before any request is processed, so an invalid
    trace leaves the limiter untouched.
    """
    trace: Sequence[float] = list(timestamps)
    previous = limiter.last_timestamp
    for position, value in enumerate(trace):
        number = _check_finite(value, f"timestamps[{position}]")
        if previous is not None and number < previous:
            raise ValueError(
                f"timestamps must be non-decreasing: timestamps[{position}]={value!r} "
                f"precedes {previous!r}"
            )
        previous = number

    decisions = tuple(limiter.allow(value) for value in trace)
    total = len(decisions)
    allowed = sum(1 for decision in decisions if decision.allowed)
    denied = total - allowed
    stats = RateLimitStats(
        total=total,
        allowed=allowed,
        denied=denied,
        rejection_rate=(denied / total) if total else 0.0,
    )
    return SimulationResult(decisions=decisions, stats=stats)
