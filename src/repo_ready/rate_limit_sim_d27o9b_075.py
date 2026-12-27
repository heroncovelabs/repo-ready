"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven by explicit timestamps in seconds
(no wall-clock access) and implemented with the standard library only:

* :class:`TokenBucket` - holds up to ``capacity`` tokens, refilled continuously
  at ``rate_per_s`` tokens per second.
* :class:`SlidingWindowCounter` - two fixed windows of ``window_s`` seconds.
  The estimate at time ``t`` is ``previous * overlap + current`` where
  ``overlap`` is the share of the previous window that still lies within the
  trailing window.

Every call to ``acquire`` returns a :class:`Decision` carrying the allow/deny
outcome, ``retry_after_s`` (``0.0`` when allowed, otherwise a strictly positive
wait) and the remaining budget.  :func:`simulate_trace` replays a whole trace
and aggregates :class:`RejectionStats`.

Precision
---------
Floats are converted to :class:`fractions.Fraction` through their shortest
decimal representation, so ``0.3`` is exactly ``3/10`` and ten refills of
``0.1`` add up to exactly one token.  Comparisons against the exact refill
boundary allow a tolerance of a few units in the last place of the timestamp,
which absorbs the rounding of ``now + retry_after_s`` performed by callers in
floating point.  ``retry_after_s`` is rounded *up* to the next float so that a
caller who waits that long is never told to wait again.

Invalid parameters, non-finite or non-numeric inputs, and non-monotonic
timestamps raise :class:`ValueError` (fail-closed).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Iterable, Union

__all__ = [
    "Decision",
    "RejectionStats",
    "SimulationResult",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate_trace",
]

Number = Union[int, float]

_MIN_TOLERANCE = Fraction(1, 10**12)
_ULPS_TOLERANCE = 4


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``remaining`` is the budget left after the decision: tokens for the bucket,
    admissible requests in the current window estimate for the counter.
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class RejectionStats:
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


@dataclass(frozen=True)
class SimulationResult:
    decisions: tuple[Decision, ...]
    stats: RejectionStats


# ---------------------------------------------------------------- validation


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _finite_number(name: str, value: object) -> float:
    if not _is_number(value):
        raise ValueError(f"{name} must be a real number, got {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def _to_fraction(value: Number) -> Fraction:
    """Exact rational for a number, using the shortest decimal repr for floats."""
    if isinstance(value, int):
        return Fraction(value)
    return Fraction(repr(float(value)))


def _positive_fraction(name: str, value: object) -> Fraction:
    number = _finite_number(name, value)
    if number <= 0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return _to_fraction(value)  # type: ignore[arg-type]


def _timestamp(value: object) -> tuple[float, Fraction]:
    number = _finite_number("timestamp", value)
    return number, _to_fraction(value)  # type: ignore[arg-type]


def _tolerance(timestamp: float) -> Fraction:
    return max(
        Fraction(_ULPS_TOLERANCE * math.ulp(abs(timestamp))),
        _MIN_TOLERANCE,
    )


def _ceil_float(value: Fraction) -> float:
    """Smallest float that is >= the exact positive ``value``."""
    result = float(value)
    if Fraction(result) < value:
        result = math.nextafter(result, math.inf)
    return result


def _check_monotonic(last: Fraction | None, now: Fraction, timestamp: object) -> None:
    if last is not None and now < last:
        raise ValueError(
            f"timestamp {timestamp!r} is earlier than previous timestamp {float(last)!r}"
        )


# ------------------------------------------------------------- token bucket


class TokenBucket:
    """Continuously refilled token bucket with explicit timestamps."""

    def __init__(
        self,
        rate_per_s: Number,
        capacity: Number,
        initial_tokens: Number | None = None,
    ) -> None:
        self._rate = _positive_fraction("rate_per_s", rate_per_s)
        self._capacity = _positive_fraction("capacity", capacity)
        if initial_tokens is None:
            self._tokens = self._capacity
        else:
            initial = _finite_number("initial_tokens", initial_tokens)
            if initial < 0:
                raise ValueError(f"initial_tokens must be >= 0, got {initial_tokens!r}")
            self._tokens = _to_fraction(initial_tokens)  # type: ignore[arg-type]
            if self._tokens > self._capacity:
                raise ValueError("initial_tokens must not exceed capacity")
        self._last: Fraction | None = None

    @property
    def rate_per_s(self) -> float:
        return float(self._rate)

    @property
    def capacity(self) -> float:
        return float(self._capacity)

    def acquire(self, timestamp: Number, cost: Number = 1) -> Decision:
        """Try to take ``cost`` tokens at ``timestamp``."""
        now_f, now = _timestamp(timestamp)
        need = _positive_fraction("cost", cost)
        if need > self._capacity:
            raise ValueError("cost must not exceed capacity")
        _check_monotonic(self._last, now, timestamp)

        if self._last is not None:
            refilled = self._tokens + self._rate * (now - self._last)
            self._tokens = min(self._capacity, refilled)
        self._last = now

        deficit = need - self._tokens
        if deficit <= self._rate * _tolerance(now_f):
            self._tokens = max(Fraction(0), self._tokens - need)
            return Decision(now_f, True, 0.0, float(self._tokens))

        wait = deficit / self._rate
        return Decision(now_f, False, _ceil_float(wait), float(self._tokens))


# ------------------------------------------------------ sliding window counter


class SlidingWindowCounter:
    """Sliding-window counter approximated by two fixed windows."""

    def __init__(self, limit: int, window_s: Number) -> None:
        if not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0:
            raise ValueError(f"limit must be a positive integer, got {limit!r}")
        self._limit = limit
        self._window = _positive_fraction("window_s", window_s)
        self._index: int | None = None
        self._current = 0
        self._previous = 0
        self._last: Fraction | None = None

    @property
    def limit(self) -> int:
        return self._limit

    @property
    def window_s(self) -> float:
        return float(self._window)

    def _roll(self, now: Fraction) -> None:
        index = math.floor(now / self._window)
        if self._index is None or index > self._index + 1:
            self._previous = 0
            self._current = 0
        elif index == self._index + 1:
            self._previous = self._current
            self._current = 0
        self._index = index

    def _estimate(self, now: Fraction) -> Fraction:
        assert self._index is not None
        start = self._index * self._window
        overlap = 1 - (now - start) / self._window
        return self._previous * overlap + self._current

    def _earliest_admission(self, now: Fraction) -> Fraction:
        """Earliest time >= ``now`` at which one more request fits the limit."""
        assert self._index is not None
        if self._estimate(now) + 1 <= self._limit:
            return now
        start = self._index * self._window
        if self._current + 1 <= self._limit:
            slack = self._limit - self._current - 1
            # previous * (1 - s) <= slack  with  s = (t - start) / window
            return start + self._window * (1 - Fraction(slack, self._previous))
        # Current window already holds too many; the next window starts with
        # previous = current and current = 0, so wait until the old count
        # has decayed enough.
        next_start = start + self._window
        return next_start + self._window * (1 - Fraction(self._limit - 1, self._current))

    def acquire(self, timestamp: Number) -> Decision:
        """Try to admit one request at ``timestamp``."""
        now_f, now = _timestamp(timestamp)
        _check_monotonic(self._last, now, timestamp)
        self._roll(now)
        self._last = now

        tol = _tolerance(now_f)
        earliest = self._earliest_admission(now)
        if earliest - now <= tol:
            self._current += 1
            remaining = max(Fraction(0), self._limit - self._estimate(now))
            return Decision(now_f, True, 0.0, float(remaining))

        remaining = max(Fraction(0), self._limit - self._estimate(now))
        return Decision(now_f, False, _ceil_float(earliest - now), float(remaining))


# ------------------------------------------------------------------ simulate


def simulate_trace(
    limiter: TokenBucket | SlidingWindowCounter,
    timestamps: Iterable[Number],
) -> SimulationResult:
    """Replay a trace of request timestamps through ``limiter``.

    The whole trace is validated before any request is processed: every
    timestamp must be a finite real number and the sequence must be
    non-decreasing.  The limiter's state is advanced by the replay.
    """
    trace = list(timestamps)
    previous: Fraction | None = None
    for item in trace:
        _, now = _timestamp(item)
        _check_monotonic(previous, now, item)
        previous = now

    decisions = tuple(limiter.acquire(item) for item in trace)
    total = len(decisions)
    allowed = sum(1 for d in decisions if d.allowed)
    rejected = total - allowed
    rejection_rate = rejected / total if total else 0.0
    max_retry = max((d.retry_after_s for d in decisions if not d.allowed), default=0.0)
    stats = RejectionStats(
        total=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejection_rate,
        max_retry_after_s=max_retry,
    )
    return SimulationResult(decisions=decisions, stats=stats)
