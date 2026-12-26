"""Deterministic rate-limit simulators: token bucket and sliding-window counter.

Pure standard library.  Time is always injected as explicit float timestamps;
nothing reads the wall clock, so a trace replays identically every run.

Two limiters are provided:

:class:`TokenBucket`
    Holds up to ``capacity`` tokens (starts full) and refills continuously at
    ``rate`` tokens per second.  Each request consumes one token.  A burst of
    up to ``capacity`` requests is absorbed at once.

:class:`SlidingWindowCounter`
    Keeps two fixed windows of ``window_s`` seconds.  The estimated load at
    time ``t`` is ``previous * overlap + current``, where ``overlap`` is the
    share of the previous window that still lies within the last
    ``window_s`` seconds.  A request is admitted while the estimate, plus one,
    stays within ``limit``.

Every decision carries ``retry_after_s``: ``0.0`` for an admitted request and,
for a denied one, the delay after which a retry at ``timestamp + retry_after_s``
(float addition, as a caller would compute it) is admitted.  Internally the
arithmetic is exact (:class:`fractions.Fraction`) and tolerances are scaled to
the float resolution of the timestamps, so that refills of 0.1 really add up
to one whole token and large timestamps do not lose the last digit.

Invalid parameters and non-monotonic or non-finite timestamps raise
:class:`ValueError` (fail-closed).

Example::

    result = simulate_token_bucket(rate=2.0, capacity=3, timestamps=[0.0] * 4)
    result.stats.rejected   # 1
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction
from typing import Callable

__all__ = [
    "Decision",
    "SimulationResult",
    "SlidingWindowCounter",
    "TokenBucket",
    "TraceStats",
    "simulate",
    "simulate_sliding_window",
    "simulate_token_bucket",
]

# Number of ulps of the timestamp magnitude that count as "the same instant".
_ULP_SLACK = 8
# Upper bound on retry-after refinement steps; the search normally needs 0-1.
_MAX_NUDGE_STEPS = 256


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``remaining`` is the number of tokens (token bucket) or requests
    (sliding window) still available right after this decision, never negative.
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class TraceStats:
    """Aggregate counts over a simulated trace."""

    total: int
    allowed: int
    rejected: int
    rejection_rate: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions plus aggregate rejection statistics."""

    decisions: tuple[Decision, ...]
    stats: TraceStats


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


def _is_real(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _positive_finite(name: str, value: object) -> float:
    if not _is_real(value):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return number


def _timestamp(value: object) -> float:
    if not _is_real(value):
        raise ValueError(f"timestamp must be a real number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"timestamp must be finite, got {value!r}")
    return number


def _check_monotonic(previous: float, timestamp: float) -> None:
    if timestamp < previous:
        raise ValueError(
            f"timestamps must be non-decreasing: {timestamp!r} < {previous!r}"
        )


def _magnitude_ulp(*values: float) -> float:
    return math.ulp(max([1.0, *(abs(v) for v in values)]))


def _remaining(value: Fraction) -> float:
    return float(max(Fraction(0), value))


def _refine_retry(now: float, candidate: float, admissible: Callable[[float], bool]) -> float:
    """Return a retry delay ``r >= candidate`` with ``admissible(now + r)``.

    The candidate is the exact boundary rounded to float; float rounding of
    ``now + r`` can land a few ulps short, so the delay is nudged upward one
    ulp of the arrival time at a time until the caller's float arithmetic
    lands inside the admitted region.
    """
    delay = max(0.0, candidate)
    for _ in range(_MAX_NUDGE_STEPS):
        arrival = now + delay
        if admissible(arrival):
            return delay
        delay += math.ulp(arrival)
    raise RuntimeError("could not compute an admissible retry_after_s")


def _finish(decisions: list[Decision]) -> SimulationResult:
    total = len(decisions)
    allowed = sum(1 for d in decisions if d.allowed)
    rejected = total - allowed
    rate = rejected / total if total else 0.0
    return SimulationResult(
        decisions=tuple(decisions),
        stats=TraceStats(total=total, allowed=allowed, rejected=rejected, rejection_rate=rate),
    )


# ---------------------------------------------------------------------------
# Token bucket
# ---------------------------------------------------------------------------


class TokenBucket:
    """Continuous-refill token bucket driven by explicit timestamps."""

    def __init__(self, rate: float, capacity: float, start: float = 0.0) -> None:
        self._rate_float = _positive_finite("rate", rate)
        self._capacity_float = _positive_finite("capacity", capacity)
        if self._capacity_float < 1.0:
            raise ValueError(f"capacity must be at least 1 token, got {capacity!r}")
        self._rate = Fraction(self._rate_float)
        self._capacity = Fraction(self._capacity_float)
        self._last = _timestamp(start)
        self._tokens = self._capacity

    @property
    def rate(self) -> float:
        return self._rate_float

    @property
    def capacity(self) -> float:
        return self._capacity_float

    @property
    def last_timestamp(self) -> float:
        return self._last

    def _tolerance(self, *times: float) -> Fraction:
        return Fraction(_ULP_SLACK * self._rate_float * _magnitude_ulp(*times))

    def _tokens_at(self, timestamp: float) -> Fraction:
        elapsed = Fraction(timestamp) - Fraction(self._last)
        return min(self._capacity, self._tokens + elapsed * self._rate)

    def _admissible(self, timestamp: float) -> bool:
        tokens = self._tokens_at(timestamp)
        return tokens >= 1 - self._tolerance(timestamp, self._last)

    def request(self, timestamp: float) -> Decision:
        """Process one request arriving at ``timestamp`` (must not go backwards)."""
        now = _timestamp(timestamp)
        _check_monotonic(self._last, now)
        tokens = self._tokens_at(now)
        self._tokens = tokens
        self._last = now
        if tokens >= 1 - self._tolerance(now):
            self._tokens = tokens - 1
            return Decision(now, True, 0.0, _remaining(self._tokens))
        deficit = 1 - tokens
        candidate = float(deficit / self._rate)
        retry = _refine_retry(now, candidate, self._admissible)
        if not math.isfinite(retry):
            raise ValueError("retry_after_s overflows for these parameters")
        return Decision(now, False, retry, _remaining(tokens))


# ---------------------------------------------------------------------------
# Sliding-window counter
# ---------------------------------------------------------------------------


class SlidingWindowCounter:
    """Two-fixed-window sliding counter driven by explicit timestamps."""

    def __init__(self, limit: int, window_s: float, start: float = 0.0) -> None:
        if not _is_real(limit) or not math.isfinite(float(limit)):
            raise ValueError(f"limit must be a positive integer, got {limit!r}")
        if float(limit) != math.floor(float(limit)) or float(limit) < 1:
            raise ValueError(f"limit must be a positive integer, got {limit!r}")
        self._limit = int(limit)
        self._window_float = _positive_finite("window_s", window_s)
        self._window = Fraction(self._window_float)
        self._last = _timestamp(start)
        self._cur_index, _ = self._locate(self._last)
        self._prev = 0
        self._cur = 0

    @property
    def limit(self) -> int:
        return self._limit

    @property
    def window_s(self) -> float:
        return self._window_float

    @property
    def last_timestamp(self) -> float:
        return self._last

    def _tol_windows(self, *times: float) -> float:
        return _ULP_SLACK * _magnitude_ulp(*times) / self._window_float

    def _locate(self, timestamp: float) -> tuple[int, float]:
        """Return (window index, fraction of that window elapsed) for a timestamp."""
        q = Fraction(timestamp) / self._window
        tol = self._tol_windows(timestamp)
        nearest = round(q)
        if abs(q - nearest) <= Fraction(tol):
            return nearest, 0.0
        index = math.floor(q)
        return index, float(q - index)

    def _state_at(self, timestamp: float) -> tuple[int, int, int, float]:
        """Return (window index, previous, current, fraction) at ``timestamp`` without mutating."""
        index, fraction = self._locate(timestamp)
        if index == self._cur_index:
            return index, self._prev, self._cur, fraction
        if index == self._cur_index + 1:
            return index, self._cur, 0, fraction
        return index, 0, 0, fraction

    def _estimate(self, prev: int, cur: int, fraction: float) -> float:
        return prev * (1.0 - fraction) + cur

    def _admissible(self, timestamp: float) -> bool:
        _, prev, cur, fraction = self._state_at(timestamp)
        estimate = prev * (1.0 - fraction) + cur
        slack = prev * self._tol_windows(timestamp, self._last)
        return estimate <= (self._limit - 1) + slack

    def _next_admissible_time(self, fraction: float, prev: int, cur: int) -> tuple[int, Fraction]:
        """Exact time (in window units, as index + fraction) of the earliest admission.

        Called only when the current request is denied, so ``cur >= 1`` or
        ``prev`` is large enough to matter.  The estimate only falls as the
        current window advances, and the previous-window term vanishes at the
        next-but-one boundary, so the answer lies in the current or next window
        or at the start of the one after that.
        """
        index = self._cur_index
        room = self._limit - 1 - cur
        if prev > 0 and room >= 0:
            needed = 1 - Fraction(room, prev)
            start = max(Fraction(fraction), needed)
            if start < 1:
                return index, start
        if cur == 0 or self._limit - 1 >= cur:
            needed_next = Fraction(0)
        else:
            needed_next = 1 - Fraction(self._limit - 1, cur)
        if needed_next < 1:
            return index + 1, max(Fraction(0), needed_next)
        return index + 2, Fraction(0)

    def request(self, timestamp: float) -> Decision:
        """Process one request arriving at ``timestamp`` (must not go backwards)."""
        now = _timestamp(timestamp)
        _check_monotonic(self._last, now)
        index, fraction = self._locate(now)
        if index != self._cur_index:
            self._prev = self._cur if index == self._cur_index + 1 else 0
            self._cur = 0
            self._cur_index = index
        self._last = now
        estimate = self._estimate(self._prev, self._cur, fraction)
        slack = self._prev * self._tol_windows(now)
        if estimate <= (self._limit - 1) + slack:
            self._cur += 1
            remaining = max(0.0, self._limit - self._estimate(self._prev, self._cur, fraction))
            return Decision(now, True, 0.0, remaining)
        remaining = max(0.0, self._limit - estimate)
        window_index, offset = self._next_admissible_time(fraction, self._prev, self._cur)
        exact_time = self._window * (window_index + offset)
        candidate = float(exact_time - Fraction(now))
        retry = _refine_retry(now, candidate, self._admissible)
        if not math.isfinite(retry):
            raise ValueError("retry_after_s overflows for these parameters")
        return Decision(now, False, retry, remaining)


# ---------------------------------------------------------------------------
# Trace simulation
# ---------------------------------------------------------------------------


def simulate(limiter: TokenBucket | SlidingWindowCounter, timestamps: Iterable[float]) -> SimulationResult:
    """Feed a trace of request timestamps through ``limiter`` and collect decisions.

    Timestamps must be finite and non-decreasing and not earlier than the
    limiter's start time; a violation raises :class:`ValueError`.
    """
    decisions: list[Decision] = []
    for raw in timestamps:
        decisions.append(limiter.request(_timestamp(raw)))
    return _finish(decisions)


def simulate_token_bucket(
    rate: float,
    capacity: float,
    timestamps: Iterable[float],
    start: float = 0.0,
) -> SimulationResult:
    """Simulate a token bucket over ``timestamps``; the bucket starts full at ``start``."""
    return simulate(TokenBucket(rate, capacity, start=start), timestamps)


def simulate_sliding_window(
    limit: int,
    window_s: float,
    timestamps: Iterable[float],
    start: float = 0.0,
) -> SimulationResult:
    """Simulate a sliding-window counter over ``timestamps`` starting at ``start``."""
    return simulate(SlidingWindowCounter(limit, window_s, start=start), timestamps)
