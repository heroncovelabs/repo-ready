"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven by explicit float timestamps (no
wall-clock access) and implemented with the standard library only:

* :class:`TokenBucket` - holds up to ``capacity`` tokens, starts full and
  refills continuously at ``rate`` tokens per second.  Bursts up to
  ``capacity`` are absorbed; sustained traffic is limited to ``rate``.
* :class:`SlidingWindowCounter` - two fixed windows of ``window_s`` seconds.
  The estimate for a moment is ``previous * overlap + current`` where
  ``previous``/``current`` are the admitted counts of the previous and current
  fixed window and ``overlap`` is the share of the previous window that still
  lies within the last ``window_s`` seconds.  At most ``limit`` requests are
  admitted per estimate.

Precision
---------
Timestamps, rates, capacities and windows are converted to
:class:`fractions.Fraction` through their shortest decimal representation
(``repr``), so ``0.1`` is exactly one tenth and ten refills of ``0.1`` seconds
at rate ``10`` give exactly one token.  All internal arithmetic is exact.

``retry_after_s`` is the exact time until the request would be admitted,
rounded *up* to the next float.  Admission accepts a deficit of at most a
small time slack (``max(2**-40, 8 * ulp(now))`` seconds worth of refill), which
absorbs the rounding error of a caller computing ``now + retry_after_s`` in
floating point.  A denied request therefore never reports ``0.0`` seconds.

Invalid parameters and non-monotonic traces raise :class:`ValueError`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Iterable, Optional, Sequence, Union

__all__ = [
    "Decision",
    "SimulationResult",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate_trace",
]

Number = Union[int, float]

_MIN_TIME_SLACK = Fraction(1, 2**40)


def _finite_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return result


def _positive_float(value: object, name: str) -> Fraction:
    result = _finite_number(value, name)
    if result <= 0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return Fraction(repr(result))


def _exact_time(value: object, name: str) -> Fraction:
    return Fraction(repr(_finite_number(value, name)))


def _time_slack(now: Fraction) -> Fraction:
    ulp = math.ulp(float(now))
    return max(_MIN_TIME_SLACK, 8 * Fraction(ulp))


def _ceil_to_float(value: Fraction) -> float:
    """Smallest float that is >= ``value`` (value must be >= 0)."""
    result = float(value)
    if Fraction(result) < value:
        result = math.nextafter(result, math.inf)
    return result


def _check_cost(cost: object, limit: Fraction) -> Fraction:
    cost_exact = _positive_float(cost, "cost")
    if cost_exact > limit:
        raise ValueError(f"cost {cost!r} exceeds the limiter capacity {float(limit)!r}")
    return cost_exact


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``retry_after_s`` is ``0.0`` when allowed.  ``remaining`` is the quota left
    after the decision (tokens for a bucket, requests for a window).
    """

    timestamp: float
    cost: float
    allowed: bool
    retry_after_s: float
    remaining: float


class TokenBucket:
    """Token bucket with continuous refill, starting full at ``start``."""

    def __init__(self, rate: Number, capacity: Number, start: Number = 0.0) -> None:
        self._rate = _positive_float(rate, "rate")
        self._capacity = _positive_float(capacity, "capacity")
        self._last = _exact_time(start, "start")
        self._tokens = self._capacity

    @property
    def rate(self) -> float:
        return float(self._rate)

    @property
    def capacity(self) -> float:
        return float(self._capacity)

    def tokens_at(self, now: Number) -> float:
        """Tokens available at ``now`` without consuming any."""
        return float(self._refilled(self._check_time(now)))

    def request(self, now: Number, cost: Number = 1.0) -> Decision:
        """Attempt to consume ``cost`` tokens at ``now``."""
        t = self._check_time(now)
        cost_exact = _check_cost(cost, self._capacity)
        tokens = self._refilled(t)
        self._last = t
        slack_tokens = self._rate * _time_slack(t)
        if tokens + slack_tokens >= cost_exact:
            self._tokens = max(Fraction(0), tokens - cost_exact)
            return Decision(float(now), float(cost), True, 0.0, float(self._tokens))
        self._tokens = tokens
        wait = (cost_exact - tokens) / self._rate
        return Decision(float(now), float(cost), False, _ceil_to_float(wait), float(tokens))

    def _refilled(self, t: Fraction) -> Fraction:
        elapsed = t - self._last
        return min(self._capacity, self._tokens + self._rate * elapsed)

    def _check_time(self, now: Number) -> Fraction:
        t = _exact_time(now, "timestamp")
        if t < self._last:
            raise ValueError(f"timestamp {now!r} is before the previous timestamp {float(self._last)!r}")
        return t


class SlidingWindowCounter:
    """Sliding-window counter built from two fixed windows of ``window_s``."""

    def __init__(self, limit: int, window_s: Number, start: Number = 0.0) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError(f"limit must be a positive integer, got {limit!r}")
        self._limit = limit
        self._window = _positive_float(window_s, "window_s")
        start_exact = _exact_time(start, "start")
        self._index = math.floor(start_exact / self._window)
        self._last = start_exact
        self._current = Fraction(0)
        self._previous = Fraction(0)

    @property
    def limit(self) -> int:
        return self._limit

    @property
    def window_s(self) -> float:
        return float(self._window)

    def estimate_at(self, now: Number) -> float:
        """Estimated admitted count over the last window at ``now``."""
        t = self._check_time(now)
        prev, curr, index = self._state_at(t)
        return float(self._estimate(t, index, prev, curr))

    def request(self, now: Number, cost: Number = 1.0) -> Decision:
        """Attempt to admit ``cost`` requests at ``now``."""
        t = self._check_time(now)
        cost_exact = _check_cost(cost, Fraction(self._limit))
        prev, curr, index = self._state_at(t)
        self._last = t
        self._index, self._previous, self._current = index, prev, curr
        threshold = Fraction(self._limit) - cost_exact
        estimate = self._estimate(t, index, prev, curr)
        slack = _time_slack(t) * Fraction(prev) / self._window
        if estimate <= threshold + slack:
            self._current = curr + cost_exact
            after = self._estimate(t, index, prev, self._current)
            return Decision(float(now), float(cost), True, 0.0, float(max(Fraction(0), self._limit - after)))
        wait = self._wait_until(t, index, prev, curr, threshold)
        return Decision(
            float(now),
            float(cost),
            False,
            _ceil_to_float(wait - t),
            float(max(Fraction(0), self._limit - estimate)),
        )

    def _estimate(self, t: Fraction, index: int, prev: Fraction, curr: Fraction) -> Fraction:
        offset = (t - index * self._window) / self._window
        return prev * (1 - offset) + curr

    def _state_at(self, t: Fraction) -> tuple[Fraction, Fraction, int]:
        index = math.floor(t / self._window)
        if index == self._index:
            return self._previous, self._current, index
        if index == self._index + 1:
            return self._current, Fraction(0), index
        return Fraction(0), Fraction(0), index

    def _wait_until(
        self, t: Fraction, index: int, prev: Fraction, curr: Fraction, threshold: Fraction
    ) -> Fraction:
        """Earliest time >= t at which the estimate is <= threshold (no new admissions)."""
        w = self._window
        # Within the current window the estimate falls linearly while prev > 0.
        if prev > 0 and curr <= threshold:
            fraction = 1 - (threshold - curr) / prev
            candidate = (index + fraction) * w
            if candidate < (index + 1) * w:
                return max(t, candidate)
        # Otherwise wait for the next window, where the previous count is ``curr``.
        next_start = (index + 1) * w
        if curr <= threshold:
            return max(t, next_start)
        fraction = 1 - threshold / curr if threshold > 0 else Fraction(1)
        return max(t, (index + 1 + fraction) * w)

    def _check_time(self, now: Number) -> Fraction:
        t = _exact_time(now, "timestamp")
        if t < self._last:
            raise ValueError(f"timestamp {now!r} is before the previous timestamp {float(self._last)!r}")
        return t


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions plus aggregate rejection statistics."""

    decisions: tuple
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


def simulate_trace(
    limiter: Union[TokenBucket, SlidingWindowCounter],
    timestamps: Iterable[Number],
    costs: Optional[Sequence[Number]] = None,
) -> SimulationResult:
    """Replay a bursty trace through ``limiter`` and collect decisions.

    ``timestamps`` must be non-decreasing; ``costs`` (default 1 per request)
    must match its length.  Any invalid input raises :class:`ValueError`
    before a result is returned.
    """
    times = list(timestamps)
    if costs is None:
        cost_list: list = [1.0] * len(times)
    else:
        cost_list = list(costs)
        if len(cost_list) != len(times):
            raise ValueError("costs must have the same length as timestamps")
    decisions = []
    for now, cost in zip(times, cost_list):
        decisions.append(limiter.request(now, cost))
    allowed = sum(1 for d in decisions if d.allowed)
    total = len(decisions)
    rejected = total - allowed
    return SimulationResult(
        decisions=tuple(decisions),
        total=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=(rejected / total) if total else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
