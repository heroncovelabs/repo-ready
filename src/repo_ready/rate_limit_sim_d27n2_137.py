"""Deterministic rate-limit simulators for API quotas.

Pure standard library.  Time is always injected as explicit float timestamps
(seconds); nothing here reads the wall clock.

Two limiters are provided:

:class:`TokenBucket`
    Holds up to ``capacity`` tokens and refills continuously at ``rate``
    tokens per second.  Each admitted request consumes one token, so a full
    bucket absorbs a burst of ``capacity`` requests before throttling.
:class:`SlidingWindowCounter`
    Keeps two fixed windows of ``window_s`` seconds.  The estimate for a
    request is ``previous * overlap + current`` where ``overlap`` is the share
    of the previous window that still overlaps the sliding window, and
    ``current`` is what was admitted in the current window.  A request is
    admitted while ``estimate + 1 <= limit``.

Precision
---------
Timestamps and rates are converted to exact rationals using their shortest
decimal representation (``repr``), so ``0.3`` means exactly ``3/10`` and ten
refills of ``0.1`` add up to exactly one token.  Timestamps produced by float
arithmetic may still be off by a few ulps, so admission tolerates a shortfall
of a few ulps of the current timestamp (and never less than ``1e-9`` s).  A
denied request therefore always reports a strictly positive ``retry_after_s``,
and a request that returns after exactly ``retry_after_s`` is admitted.

Invalid inputs (non-finite or non-positive rates and capacities, capacities
below one request, non-integer window limits, non-finite or decreasing
timestamps) raise :class:`ValueError`; the simulator never guesses.

Example::

    bucket = TokenBucket(rate=2.0, capacity=3.0)
    result = simulate(bucket, [0.0, 0.0, 0.0, 0.0, 0.5])
    result.stats.rejected  # 1 (the fourth burst request)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Iterable, List, Optional, Union

__all__ = [
    "Decision",
    "RateLimitStats",
    "SimulationResult",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate",
]

Number = Union[int, float]

_ABS_TIME_TOLERANCE = 1e-9  # seconds
_ULP_TIME_TOLERANCE = 8.0  # multiples of ulp(now) for float round-off


@dataclass(frozen=True)
class Decision:
    """Outcome of one simulated request."""

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class RateLimitStats:
    """Aggregate counts for a simulated trace."""

    total: int
    allowed: int
    rejected: int

    @property
    def rejection_rate(self) -> float:
        return self.rejected / self.total if self.total else 0.0


@dataclass(frozen=True)
class SimulationResult:
    decisions: List[Decision]
    stats: RateLimitStats


# ---------------------------------------------------------------------------
# validation helpers


def _is_real(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _positive_finite(name: str, value: object) -> float:
    if not _is_real(value):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return value


def _timestamp(value: object) -> float:
    if not _is_real(value):
        raise ValueError(f"timestamp must be a real number, got {value!r}")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"timestamp must be finite, got {value!r}")
    return value


def _exact(value: Number) -> Fraction:
    """Exact rational of the shortest decimal representation of ``value``."""
    if isinstance(value, int):
        return Fraction(value)
    return Fraction(repr(float(value)))


def _time_tolerance(now: float) -> Fraction:
    """Allowed shortfall, in seconds, for a request stamped ``now``."""
    ulp = math.ulp(now) if now else 0.0
    return _exact(max(_ABS_TIME_TOLERANCE, _ULP_TIME_TOLERANCE * ulp))


def _floor_div(value: Fraction, step: Fraction) -> int:
    return math.floor(value / step)


# ---------------------------------------------------------------------------
# limiters


class TokenBucket:
    """Token bucket refilled continuously at ``rate`` tokens per second.

    The bucket starts full at ``start_time``.
    """

    def __init__(self, rate: Number, capacity: Number, start_time: Number = 0.0) -> None:
        self._rate_f = _positive_finite("rate", rate)
        self._capacity_f = _positive_finite("capacity", capacity)
        if self._capacity_f < 1:
            raise ValueError(
                f"capacity must be at least 1 token, got {self._capacity_f!r}"
            )
        start = _timestamp(start_time)
        self._rate = _exact(self._rate_f)
        self._capacity = _exact(self._capacity_f)
        self._tokens = self._capacity
        self._now = _exact(start)
        self._now_f = start

    @property
    def rate(self) -> float:
        return self._rate_f

    @property
    def capacity(self) -> float:
        return self._capacity_f

    def allow(self, now: Number) -> Decision:
        """Decide one request arriving at ``now`` and update the bucket."""
        t = _timestamp(now)
        if t < self._now_f:
            raise ValueError(
                f"timestamps must be non-decreasing: {t!r} < {self._now_f!r}"
            )
        t_exact = _exact(t)
        self._tokens = min(
            self._capacity, self._tokens + (t_exact - self._now) * self._rate
        )
        self._now = t_exact
        self._now_f = t

        slack = _time_tolerance(t) * self._rate
        if self._tokens >= 1 - slack:
            self._tokens -= 1
            allowed = True
            retry = 0.0
        else:
            allowed = False
            retry = float((1 - self._tokens) / self._rate)
        remaining = float(max(Fraction(0), self._tokens))
        return Decision(
            timestamp=t,
            allowed=allowed,
            retry_after_s=retry,
            remaining=remaining,
        )


class SlidingWindowCounter:
    """Sliding-window counter over two fixed windows.

    At most ``limit`` requests are admitted in any sliding window of
    ``window_s`` seconds, estimated as the previous fixed window's count
    weighted by its remaining overlap plus the current fixed window's count.
    """

    def __init__(self, limit: Number, window_s: Number, start_time: Number = 0.0) -> None:
        if not _is_real(limit) or isinstance(limit, float) and not float(limit).is_integer():
            raise ValueError(f"limit must be a whole number of requests, got {limit!r}")
        if int(limit) < 1:
            raise ValueError(f"limit must be at least 1, got {limit!r}")
        self._limit = int(limit)
        self._window_f = _positive_finite("window_s", window_s)
        self._window = _exact(self._window_f)
        start = _timestamp(start_time)
        self._now_f = start
        self._cur_idx = _floor_div(_exact(start), self._window)
        self._prev = 0
        self._cur = 0

    @property
    def limit(self) -> int:
        return self._limit

    @property
    def window_s(self) -> float:
        return self._window_f

    def _estimate(self, t: Fraction) -> Fraction:
        offset = t - self._cur_idx * self._window
        weight = 1 - offset / self._window
        return self._prev * weight + self._cur

    def _retry_time(self, t: Fraction) -> Fraction:
        """Earliest exact time >= ``t`` at which one more request fits.

        Assumes no further admissions, so the state only decays.
        """
        limit = self._limit
        start = self._cur_idx * self._window
        prev, cur = self._prev, self._cur
        now = t
        while True:
            offset = now - start
            if prev * (1 - offset / self._window) + cur + 1 <= limit:
                return now
            if cur + 1 <= limit:
                # Violated at ``now`` so prev > 0 here.
                candidate = start + self._window * (1 - Fraction(limit - 1 - cur, prev))
                if candidate < start + self._window:
                    return candidate
            start += self._window
            prev, cur = cur, 0
            now = start

    def allow(self, now: Number) -> Decision:
        """Decide one request arriving at ``now`` and update the counters."""
        t = _timestamp(now)
        if t < self._now_f:
            raise ValueError(
                f"timestamps must be non-decreasing: {t!r} < {self._now_f!r}"
            )
        t_exact = _exact(t)
        idx = _floor_div(t_exact, self._window)
        if idx > self._cur_idx:
            self._prev = self._cur if idx == self._cur_idx + 1 else 0
            self._cur = 0
            self._cur_idx = idx
        self._now_f = t

        estimate = self._estimate(t_exact)
        slack = Fraction(1, 10**9) + (
            self._prev / self._window * _time_tolerance(t)
        )
        if estimate + 1 <= self._limit + slack:
            self._cur += 1
            allowed = True
            retry = 0.0
            after = estimate + 1
        else:
            allowed = False
            retry = float(self._retry_time(t_exact) - t_exact)
            after = estimate
        remaining = max(0, math.floor(self._limit - after + slack))
        return Decision(
            timestamp=t,
            allowed=allowed,
            retry_after_s=retry,
            remaining=float(remaining),
        )


# ---------------------------------------------------------------------------
# trace simulation


def _validate_trace(timestamps: Iterable[Number]) -> List[float]:
    values: List[float] = []
    previous: Optional[float] = None
    for raw in timestamps:
        t = _timestamp(raw)
        if previous is not None and t < previous:
            raise ValueError(
                f"trace timestamps must be non-decreasing: {t!r} follows {previous!r}"
            )
        values.append(t)
        previous = t
    return values


def simulate(limiter: Union[TokenBucket, SlidingWindowCounter], timestamps: Iterable[Number]) -> SimulationResult:
    """Run a bursty trace of request timestamps through ``limiter``.

    The whole trace is validated before the limiter is touched, so an invalid
    trace leaves the limiter state unchanged.
    """
    values = _validate_trace(timestamps)
    decisions = [limiter.allow(t) for t in values]
    allowed = sum(1 for d in decisions if d.allowed)
    stats = RateLimitStats(
        total=len(decisions),
        allowed=allowed,
        rejected=len(decisions) - allowed,
    )
    return SimulationResult(decisions=decisions, stats=stats)
