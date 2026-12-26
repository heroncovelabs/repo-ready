"""Deterministic rate-limit simulators: token bucket and sliding-window counter.

Both limiters are driven by explicit timestamps in seconds (no wall clock) and
use only the standard library.  Each ``request(ts)`` call returns a
:class:`Decision` with the allow/deny outcome, ``retry_after_s`` (0.0 when
allowed, otherwise a strictly positive wait) and the remaining quota.

Exact time arithmetic
---------------------
A float timestamp or rate is read as its shortest decimal representation
(``repr``) and all bookkeeping uses :class:`fractions.Fraction`.  So ``0.3`` is
exactly 3/10, ten refills of ``0.1`` give exactly one token, and large
timestamps do not lose their last digit.  ``retry_after_s`` is the float that a
client adds to the denied timestamp: ``ts + retry_after_s`` is always admitted
(the value is nudged up by ulps when float rounding requires it).

Token bucket: ``TokenBucket(rate, capacity, start)`` starts full at
``capacity`` tokens; tokens refill at ``rate`` per second up to ``capacity``;
each request consumes one token.

Sliding-window counter: ``SlidingWindowCounter(limit, window_s)`` keeps the
counts admitted in two fixed windows.  The estimate at time ``t`` is
``previous * overlap + current`` where ``overlap`` is the share of the previous
window that still lies within the last ``window_s`` seconds.  A request is
admitted while ``estimate + 1 <= limit``.

:func:`simulate` replays a monotonic trace of timestamps through a limiter and
returns per-request decisions and aggregate rejection statistics.  Invalid
parameters or traces raise :class:`ValueError`.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction
from typing import Union

Number = Union[int, float]


@dataclass(frozen=True)
class Decision:
    """Outcome of one request."""

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining_tokens: float


@dataclass(frozen=True)
class RejectionStats:
    """Aggregate outcome of a simulated trace."""

    total: int
    allowed: int
    denied: int
    rejection_rate: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions plus aggregate statistics."""

    decisions: tuple[Decision, ...]
    stats: RejectionStats


def _exact(value: object, name: str, *, positive: bool = False) -> Fraction:
    """Return the exact decimal value of a finite, non-negative (or positive) real."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number")
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
        exact = Fraction(repr(value))
    else:
        exact = Fraction(value)
    if exact < 0 or (positive and exact == 0):
        raise ValueError(f"{name} must be {'positive' if positive else 'non-negative'}")
    return exact


def _timestamp(value: object) -> Fraction:
    return _exact(value, "timestamp")


def _check_monotonic(ts: Fraction, last: Fraction) -> None:
    if ts < last:
        raise ValueError("timestamps must be non-decreasing")


def _next_up(value: float) -> float:
    return math.nextafter(value, math.inf)


def _retry_float(ts: object, wait: Fraction, admits) -> float:
    """Smallest float ``f`` near ``wait`` such that ``admits(ts + f)`` holds.

    ``ts + f`` is evaluated in float arithmetic, exactly as a client would
    compute the retry time, so the admission check matches what the caller does.
    """
    try:
        f = float(wait)
    except OverflowError as exc:
        raise ValueError("retry_after_s is too large to represent") from exc
    if f <= 0.0:
        f = _next_up(0.0)
    while True:
        target = ts + f
        if admits(_timestamp(target)):
            return f
        f = _next_up(target) - ts


class TokenBucket:
    """Token bucket refilled at ``rate`` tokens/second, holding up to ``capacity``."""

    def __init__(self, rate: Number, capacity: Number, start: Number = 0.0) -> None:
        self._rate = _exact(rate, "rate", positive=True)
        cap = _exact(capacity, "capacity", positive=True)
        if cap < 1:
            raise ValueError("capacity must be at least 1 token")
        self._capacity = cap
        self._last = _timestamp(start)
        self._tokens = cap

    def _tokens_at(self, ts: Fraction, tokens: Fraction, last: Fraction) -> Fraction:
        return min(self._capacity, tokens + (ts - last) * self._rate)

    def request(self, ts: Number) -> Decision:
        """Process one request at timestamp ``ts`` (seconds, non-decreasing)."""
        now = _timestamp(ts)
        _check_monotonic(now, self._last)
        tokens = self._tokens_at(now, self._tokens, self._last)
        if tokens >= 1:
            tokens -= 1
            allowed, retry = True, 0.0
        else:
            allowed = False
            base, have = now, tokens
            wait = (1 - have) / self._rate
            retry = _retry_float(
                ts,
                wait,
                lambda when: have + (when - base) * self._rate >= 1,
            )
        self._tokens = tokens
        self._last = now
        return Decision(float(ts), allowed, retry, float(tokens))


class SlidingWindowCounter:
    """Sliding-window counter allowing ``limit`` requests per ``window_s`` seconds."""

    def __init__(self, limit: int, window_s: Number) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError("limit must be an integer")
        if limit < 1:
            raise ValueError("limit must be positive")
        self._limit = limit
        self._window = _exact(window_s, "window_s", positive=True)
        self._last = Fraction(0)
        self._index = 0
        self._prev = 0
        self._curr = 0

    def _state_at(self, when: Fraction, index: int, prev: int, curr: int) -> tuple[int, int, int]:
        """Window index and counts at ``when``, given the stored base state."""
        idx = math.floor(when / self._window)
        if idx == index:
            return idx, prev, curr
        if idx == index + 1:
            return idx, curr, 0
        return idx, 0, 0

    def _estimate(self, when: Fraction, index: int, prev: int, curr: int) -> Fraction:
        idx, p, c = self._state_at(when, index, prev, curr)
        overlap = 1 - (when - idx * self._window) / self._window
        return p * overlap + c

    def _retry_time(self, now: Fraction) -> Fraction:
        """Earliest exact time at or after ``now`` where one more request fits."""
        index, prev, curr = self._index, self._prev, self._curr
        cur_idx = math.floor(now / self._window)
        if cur_idx == index:
            base_p, base_c = prev, curr
        elif cur_idx == index + 1:
            base_p, base_c = curr, 0
        else:
            base_p, base_c = 0, 0
        for w in range(cur_idx, cur_idx + 3):
            if w == cur_idx:
                p, c = base_p, base_c
            else:
                # Window cur_idx+1 has the counts of cur_idx as its previous window.
                p, c = (base_c, 0) if w == cur_idx + 1 else (0, 0)
            if c + 1 > self._limit:
                continue
            start_w = w * self._window
            start = max(now, start_w)
            est = p * (1 - (start - start_w) / self._window) + c
            if est + 1 <= self._limit:
                return start
            # p > 0 here, since est at start exceeds limit - 1 but c + 1 <= limit.
            offset = self._window * (1 - Fraction(self._limit - 1 - c, 1) / p)
            candidate = start_w + offset
            if candidate < start_w + self._window:
                return candidate
        raise AssertionError("unreachable: a later window always admits")

    def request(self, ts: Number) -> Decision:
        """Process one request at timestamp ``ts`` (seconds, non-decreasing)."""
        now = _timestamp(ts)
        _check_monotonic(now, self._last)
        idx, prev, curr = self._state_at(now, self._index, self._prev, self._curr)
        est = self._estimate(now, self._index, self._prev, self._curr)
        if est + 1 <= self._limit:
            allowed, retry = True, 0.0
            curr += 1
            est += 1
        else:
            allowed = False
            target = self._retry_time(now)
            base_index, base_prev, base_curr = self._index, self._prev, self._curr
            retry = _retry_float(
                ts,
                target - now,
                lambda when: self._estimate(when, base_index, base_prev, base_curr) + 1 <= self._limit,
            )
        self._index, self._prev, self._curr = idx, prev, curr
        self._last = now
        return Decision(float(ts), allowed, retry, float(self._limit - est))


def simulate(limiter: Union[TokenBucket, SlidingWindowCounter], trace: Iterable[Number]) -> SimulationResult:
    """Replay a non-decreasing trace of timestamps through ``limiter``.

    The whole trace is validated before any request is processed.  A trace that
    starts before the limiter's last processed time raises :class:`ValueError`.
    """
    timestamps = list(trace)
    exact = [_timestamp(ts) for ts in timestamps]
    for earlier, later in zip(exact, exact[1:]):
        _check_monotonic(later, earlier)
    decisions = tuple(limiter.request(ts) for ts in timestamps)
    total = len(decisions)
    allowed = sum(1 for d in decisions if d.allowed)
    denied = total - allowed
    rate = denied / total if total else 0.0
    return SimulationResult(decisions, RejectionStats(total, allowed, denied, rate))
