"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided:

* :class:`TokenBucket` - tokens refill continuously at ``rate`` per second up
  to ``capacity``; a request spends ``cost`` tokens (default 1).
* :class:`SlidingWindowCounter` - two fixed windows of ``window_s`` seconds.
  The estimate is ``previous * overlap + current`` where ``overlap`` is the
  share of the previous window that still lies inside the sliding window.

All time is supplied explicitly as finite float timestamps in seconds; no
wall-clock calls are made and only the standard library is used.

Arithmetic is exact: every float input is taken at its shortest round-trip
decimal representation (``repr``) and handled with :class:`fractions.Fraction`,
so ``0.1`` refilled ten times yields exactly one token.  To absorb the rounding
a caller introduces when it computes ``now + retry_after_s`` in floats, a
decision is admitted when the limiter would admit it up to a tiny tolerance of
a few units in the last place of the timestamp.  ``retry_after_s`` is rounded
*up* to the next float, so a request retried after exactly that delay is
admitted, and a denied request is never told to wait ``0.0`` seconds.

Invalid parameters and non-monotonic traces raise :class:`ValueError`
(fail-closed).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Union

Number = Union[int, float]

# Tolerance, in units of the last place of the timestamp, that absorbs float
# rounding when a caller computes ``now + retry_after_s``.
_TOLERANCE_ULPS = 8


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``retry_after_s`` is 0.0 when allowed and strictly positive when denied.
    ``remaining`` is the quota left after this request (tokens for a bucket,
    estimated requests of headroom for a sliding window), never negative.
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class RejectionStats:
    total: int
    allowed: int
    denied: int
    rejection_rate: float
    max_retry_after_s: float


@dataclass(frozen=True)
class SimulationResult:
    decisions: tuple[Decision, ...]
    stats: RejectionStats


def _check_real(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{name} must be finite")


def _positive(name: str, value: object) -> Number:
    _check_real(name, value)
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value  # type: ignore[return-value]


def _timestamp(value: object) -> float:
    _check_real("timestamp", value)
    return float(value)  # type: ignore[arg-type]


def _exact(value: Number) -> Fraction:
    """Exact value of a float at its shortest round-trip decimal form."""
    if isinstance(value, int):
        return Fraction(value)
    return Fraction(repr(float(value)))


def _tolerance(timestamp: float) -> Fraction:
    ulp = math.ulp(max(abs(timestamp), 1.0))
    return _TOLERANCE_ULPS * _exact(ulp)


def _round_up(value: Fraction) -> float:
    """Smallest float that is >= ``value`` (``inf`` if out of float range)."""
    try:
        f = float(value)
    except OverflowError:
        return math.inf
    if Fraction(f) < value:
        f = math.nextafter(f, math.inf)
    return f


def _retry_after(target: Fraction, now: Fraction) -> float:
    delta = target - now
    if delta <= 0:
        # Denial implies a future admission time; fail closed if violated.
        raise ValueError("internal error: non-positive retry interval")
    return _round_up(delta)


class TokenBucket:
    """Token bucket with continuous refill driven by explicit timestamps."""

    def __init__(
        self,
        rate: Number,
        capacity: Number,
        initial_tokens: Number | None = None,
        start: float = 0.0,
    ) -> None:
        self._rate_value = _positive("rate", rate)
        self._capacity_value = _positive("capacity", capacity)
        if initial_tokens is None:
            initial_tokens = capacity
        _check_real("initial_tokens", initial_tokens)
        if initial_tokens < 0 or initial_tokens > capacity:
            raise ValueError("initial_tokens must be between 0 and capacity")
        self._rate = _exact(rate)
        self._capacity = _exact(capacity)
        self._tokens = _exact(initial_tokens)
        # Refill accrues from ``start``, the explicit time the bucket was filled.
        self._last: Fraction | None = _exact(_timestamp(start))

    @property
    def rate(self) -> float:
        return float(self._rate_value)

    @property
    def capacity(self) -> float:
        return float(self._capacity_value)

    def try_acquire(self, timestamp: float, cost: Number = 1) -> Decision:
        ts = _timestamp(timestamp)
        _check_real("cost", cost)
        if cost <= 0:
            raise ValueError("cost must be positive")
        if cost > self._capacity_value:
            raise ValueError("cost must not exceed capacity")
        now = _exact(ts)
        if now < self._last:
            raise ValueError("timestamps must be monotonically non-decreasing")
        avail = min(self._capacity, self._tokens + (now - self._last) * self._rate)
        self._last = now
        cost_q = _exact(cost)
        tol = _tolerance(ts)
        if avail + self._rate * tol >= cost_q:
            self._tokens = max(Fraction(0), avail - cost_q)
            return Decision(ts, True, 0.0, float(self._tokens))
        self._tokens = avail
        # Exact time at which the bucket holds ``cost``; admission at this time
        # still succeeds because the check carries the rounding tolerance.
        target = now + (cost_q - avail) / self._rate
        return Decision(ts, False, _retry_after(target, now), float(avail))

    def simulate(
        self, timestamps: Iterable[Number], costs: Sequence[Number] | None = None
    ) -> SimulationResult:
        return _simulate(self, timestamps, costs)


class SlidingWindowCounter:
    """Sliding-window counter over two fixed windows of ``window_s`` seconds."""

    def __init__(self, limit: int, window_s: Number) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError("limit must be an integer")
        if limit <= 0:
            raise ValueError("limit must be positive")
        self._limit = limit
        self._window_value = _positive("window_s", window_s)
        self._window = _exact(window_s)
        self._index: int | None = None
        self._current = 0
        self._previous = 0
        self._last: Fraction | None = None

    @property
    def limit(self) -> int:
        return self._limit

    @property
    def window_s(self) -> float:
        return float(self._window_value)

    def _advance(self, now: Fraction) -> int:
        index = math.floor(now / self._window)
        if self._index is None:
            self._index = index
        elif index == self._index + 1:
            self._previous, self._current = self._current, 0
            self._index = index
        elif index > self._index + 1:
            self._previous, self._current = 0, 0
            self._index = index
        return index

    def _estimate(self, offset: Fraction) -> Fraction:
        """Estimated count given ``offset`` seconds into the current window."""
        overlap = max(Fraction(0), 1 - offset / self._window)
        return overlap * self._previous + self._current

    def try_acquire(self, timestamp: float) -> Decision:
        ts = _timestamp(timestamp)
        now = _exact(ts)
        if self._last is not None and now < self._last:
            raise ValueError("timestamps must be monotonically non-decreasing")
        self._last = now
        index = self._advance(now)
        start = index * self._window
        tol = _tolerance(ts)
        offset = now - start + tol
        estimate = self._estimate(offset)
        if estimate + 1 <= self._limit:
            self._current += 1
            remaining = self._limit - self._estimate(offset)
            return Decision(ts, True, 0.0, float(max(Fraction(0), remaining)))
        target = self._earliest_admit(now)
        remaining = self._limit - estimate
        return Decision(ts, False, _retry_after(target, now), float(max(Fraction(0), remaining)))

    def _earliest_admit(self, now: Fraction) -> Fraction:
        """Earliest time (no further admissions) at which a request fits.

        Returned as an exact absolute time; the admission check at that time
        succeeds because it carries the rounding tolerance.  Only the current and
        next window need to be examined: from two windows ahead the estimate
        is zero.
        """
        assert self._index is not None
        for step in (0, 1):
            window_index = self._index + step
            start = window_index * self._window
            if step == 0:
                prev, cur = self._previous, self._current
            else:
                prev, cur = self._current, 0
            headroom = self._limit - 1 - cur
            if headroom < 0:
                continue  # current-window count alone already blocks this window
            if prev == 0 or Fraction(headroom) >= prev:
                offset = Fraction(0)
            else:
                # prev * (1 - x / W) <= headroom  <=>  x >= W * (1 - headroom / prev)
                offset = self._window * (1 - Fraction(headroom, prev))
            if offset < self._window:
                # Denial at ``now`` means the threshold lies strictly after it.
                return start + offset
        raise ValueError("internal error: no admission window found")

    def simulate(self, timestamps: Iterable[Number]) -> SimulationResult:
        return _simulate(self, timestamps, None)


def _simulate(
    limiter: TokenBucket | SlidingWindowCounter,
    timestamps: Iterable[Number],
    costs: Sequence[Number] | None,
) -> SimulationResult:
    times = list(timestamps)
    for ts in times:
        _check_real("timestamp", ts)
    for a, b in zip(times, times[1:]):
        if b < a:
            raise ValueError("timestamps must be monotonically non-decreasing")
    if isinstance(limiter, TokenBucket):
        if costs is None:
            cost_list: list[Number] = [1] * len(times)
        else:
            cost_list = list(costs)
            if len(cost_list) != len(times):
                raise ValueError("costs must match timestamps in length")
        decisions = tuple(
            limiter.try_acquire(ts, cost) for ts, cost in zip(times, cost_list)
        )
    else:
        if costs is not None:
            raise ValueError("sliding window counter does not accept costs")
        decisions = tuple(limiter.try_acquire(ts) for ts in times)
    return SimulationResult(decisions, _stats(decisions))


def _stats(decisions: Sequence[Decision]) -> RejectionStats:
    total = len(decisions)
    allowed = sum(1 for d in decisions if d.allowed)
    denied = total - allowed
    rate = denied / total if total else 0.0
    max_retry = max((d.retry_after_s for d in decisions if not d.allowed), default=0.0)
    return RejectionStats(total, allowed, denied, rate, max_retry)


__all__ = [
    "Decision",
    "RejectionStats",
    "SimulationResult",
    "SlidingWindowCounter",
    "TokenBucket",
]
