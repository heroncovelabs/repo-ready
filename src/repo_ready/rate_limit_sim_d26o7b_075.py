"""Deterministic rate-limit simulators: token bucket and sliding-window counter.

Both limiters are driven entirely by explicit float timestamps supplied by the
caller; they never read the wall clock and use only the standard library.

Arithmetic is exact: every float input is interpreted through its shortest
decimal representation (``repr``) and held as a :class:`fractions.Fraction`, so
``0.1`` contributes exactly one tenth of a second and ten refills of ``0.1``
at one token per second yield exactly one whole token.

Retry-after values are rounded *up* to the next float, so a denied request is
never told to wait 0.0 seconds.  A request is admitted when it arrives no
earlier than the moment the quota becomes available, allowing a tolerance of
2**-46 relative to the timestamps involved.  That tolerance absorbs the
rounding a caller introduces when computing ``now + retry_after_s`` in float
arithmetic, so a request that returns exactly ``retry_after_s`` later is
admitted.

Invalid parameters and non-monotonic traces fail closed with ``ValueError``
before any limiter state is changed.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction
from typing import Union

__all__ = [
    "Decision",
    "RejectionStats",
    "SimulationResult",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate",
]

# Relative tolerance on admission times (about 16 float ulps).
_TOLERANCE = Fraction(1, 2**46)

Number = Union[int, float]


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request.

    ``retry_after_s`` is 0.0 for allowed requests.  ``remaining`` is the
    quota left after the decision (tokens for the bucket, requests of headroom
    for the sliding window), never negative.
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class RejectionStats:
    """Aggregate counts over a simulated trace."""

    total: int
    allowed: int
    denied: int
    rejection_rate: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions plus aggregate rejection statistics."""

    decisions: tuple[Decision, ...]
    stats: RejectionStats


def _exact_positive(name: str, value: object) -> Fraction:
    """Return a finite, strictly positive number as an exact Fraction."""
    exact = _exact_real(name, value)
    if exact <= 0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return exact


def _exact_real(name: str, value: object) -> Fraction:
    """Return a finite real number as an exact Fraction (decimal semantics)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number, got {type(value).__name__}")
    if isinstance(value, int):
        return Fraction(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return Fraction(repr(float(value)))


def _timestamp(name: str, value: object) -> tuple[float, Fraction]:
    """Validate a float timestamp and return (float value, exact value)."""
    exact = _exact_real(name, value)
    return float(value), exact


def _float_up(value: Fraction) -> float:
    """Round a positive exact duration up to a float, never below it."""
    result = float(value)
    if Fraction(result) < value:
        result = math.nextafter(result, math.inf)
    return result


def _tolerance(*magnitudes: Fraction) -> Fraction:
    """Admission tolerance scaled to the magnitude of the timestamps involved."""
    scale = max((abs(m) for m in magnitudes), default=Fraction(1))
    return _TOLERANCE * max(scale, Fraction(1))


class _Limiter:
    """Shared monotonic-timestamp bookkeeping."""

    _last_raw: float

    def _check_monotonic(self, raw: float) -> None:
        if raw < self._last_raw:
            raise ValueError(
                f"timestamps must be non-decreasing: {raw!r} < {self._last_raw!r}"
            )


class TokenBucket(_Limiter):
    """Token bucket holding up to ``capacity`` tokens, refilled at ``refill_rate``.

    The bucket starts full at ``start_ts``.  Each request consumes one token.
    """

    def __init__(
        self, capacity: Number, refill_rate: Number, start_ts: Number = 0.0
    ) -> None:
        cap = _exact_positive("capacity", capacity)
        if cap < 1:
            raise ValueError(f"capacity must be at least 1 token, got {capacity!r}")
        self._capacity = cap
        self._rate = _exact_positive("refill_rate", refill_rate)
        start_raw, start = _timestamp("start_ts", start_ts)
        self._tokens: Fraction = cap
        self._last: Fraction = start
        self._last_raw = start_raw

    def acquire(self, ts: Number) -> Decision:
        """Process one request arriving at ``ts`` and return its decision."""
        raw, now = _timestamp("ts", ts)
        self._check_monotonic(raw)

        tokens = min(self._capacity, self._tokens + self._rate * (now - self._last))
        if tokens >= 1:
            tokens -= 1
            self._commit(now, tokens, raw)
            return Decision(raw, True, 0.0, float(tokens))

        ready = now + (1 - tokens) / self._rate
        if now >= ready - _tolerance(now, ready):
            self._commit(now, Fraction(0), raw)
            return Decision(raw, True, 0.0, 0.0)

        self._commit(now, tokens, raw)
        return Decision(raw, False, _float_up(ready - now), float(tokens))

    def _commit(self, now: Fraction, tokens: Fraction, raw: float) -> None:
        self._tokens = tokens
        self._last = now
        self._last_raw = raw


class SlidingWindowCounter(_Limiter):
    """Sliding-window counter over two fixed windows of ``window_s`` seconds.

    The estimate at time ``t`` is ``previous * share + current`` where
    ``share`` is the fraction of the previous window that still overlaps the
    trailing ``window_s`` seconds.  A request is admitted while the estimate
    plus one stays within ``limit``.
    """

    def __init__(self, limit: int, window_s: Number, start_ts: Number = 0.0) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError(f"limit must be an integer, got {limit!r}")
        if limit < 1:
            raise ValueError(f"limit must be at least 1, got {limit!r}")
        self._limit = Fraction(limit)
        self._window = _exact_positive("window_s", window_s)
        start_raw, start = _timestamp("start_ts", start_ts)
        self._index = math.floor(start / self._window)
        self._current = 0
        self._previous = 0
        self._last_raw = start_raw

    def _roll(self, now: Fraction) -> None:
        index = math.floor(now / self._window)
        if index > self._index:
            self._previous = self._current if index == self._index + 1 else 0
            self._current = 0
            self._index = index

    def _estimate(self, now: Fraction) -> Fraction:
        window_start = self._index * self._window
        share = 1 - (now - window_start) / self._window
        return self._previous * share + self._current

    def acquire(self, ts: Number) -> Decision:
        """Process one request arriving at ``ts`` and return its decision."""
        raw, now = _timestamp("ts", ts)
        self._check_monotonic(raw)
        self._roll(now)

        estimate = self._estimate(now)
        if estimate + 1 <= self._limit:
            self._current += 1
            self._last_raw = raw
            return Decision(raw, True, 0.0, float(self._limit - estimate - 1))

        ready = self._ready_time(now)
        if now >= ready - _tolerance(now, ready):
            self._current += 1
            self._last_raw = raw
            return Decision(raw, True, 0.0, 0.0)

        self._last_raw = raw
        remaining = max(Fraction(0), self._limit - estimate)
        return Decision(raw, False, _float_up(ready - now), float(remaining))

    def _ready_time(self, now: Fraction) -> Fraction:
        """Earliest time at or after ``now`` that a request would be admitted.

        Assumes no further admissions.  Within the current window the estimate
        falls linearly as the previous window's share shrinks; if the current
        window alone already fills the limit, the wait extends into the next
        window, where the current count becomes the previous count.
        """
        window_start = self._index * self._window
        if self._current + 1 <= self._limit:
            # previous > 0 here, otherwise the request would already be admitted.
            fraction = (self._limit - self._current - 1) / self._previous
            return window_start + self._window * (1 - fraction)
        next_start = window_start + self._window
        fraction = (self._limit - 1) / self._current
        return next_start + self._window * (1 - fraction)


def _validated_trace(trace: Iterable[Number]) -> tuple[float, ...]:
    """Validate every timestamp in a trace before any state is touched."""
    values: list[float] = []
    previous: float | None = None
    for position, ts in enumerate(trace):
        raw, _ = _timestamp(f"trace[{position}]", ts)
        if previous is not None and raw < previous:
            raise ValueError(
                f"trace must be non-decreasing: trace[{position}]={raw!r} < {previous!r}"
            )
        previous = raw
        values.append(raw)
    return tuple(values)


def simulate(
    limiter: TokenBucket | SlidingWindowCounter, trace: Iterable[Number]
) -> SimulationResult:
    """Run a monotonic trace of request timestamps through ``limiter``.

    The whole trace is validated before the first request is processed, so a
    malformed trace leaves the limiter untouched.
    """
    timestamps = _validated_trace(trace)
    decisions = tuple(limiter.acquire(ts) for ts in timestamps)
    total = len(decisions)
    allowed = sum(1 for d in decisions if d.allowed)
    denied = total - allowed
    rate = denied / total if total else 0.0
    stats = RejectionStats(total=total, allowed=allowed, denied=denied, rejection_rate=rate)
    return SimulationResult(decisions=decisions, stats=stats)
