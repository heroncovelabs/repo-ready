"""Deterministic rate-limit simulators: token bucket and sliding-window counter.

Both limiters are driven by explicit float timestamps (seconds); they never
read the wall clock and use only the standard library.

Arithmetic is exact with respect to the decimal values the caller wrote: every
float input is converted through its shortest round-trip ``repr`` and all
refill / window math is done in ``decimal`` with generous precision.  This keeps
results such as "ten refills of 0.1 give one whole token" and "a request that
returns after exactly ``retry_after_s`` is admitted" true at any scale, where
plain binary floats would miss by the last digit.

``retry_after_s`` is returned as a float chosen so that ``timestamp + retry``
(computed in float arithmetic by the caller) is at or after the moment the
request becomes admissible.  A denied request therefore never receives 0.0.

Inputs are validated fail-closed: rates, capacities, limits and windows must be
finite and positive, timestamps must be finite and non-decreasing, and any
violation raises ``ValueError``.

Example::

    bucket = TokenBucket(rate_per_s=5.0, capacity=10.0)
    report = simulate(bucket, [0.0] * 12 + [1.0])
    report.stats.denied  # 2
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from decimal import ROUND_FLOOR, Decimal, localcontext
from typing import Union

__all__ = [
    "Decision",
    "SimulationStats",
    "SimulationReport",
    "TokenBucket",
    "SlidingWindowCounter",
    "simulate",
]

_PREC = 80
Number = Union[int, float]


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``retry_after_s`` is 0.0 for allowed requests and a strictly positive float
    for denied ones.  ``remaining`` is the capacity left after the decision
    (tokens for a bucket, admissions left in the window for a counter).
    """

    timestamp_s: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationStats:
    """Aggregate counts for a simulated trace."""

    total: int
    allowed: int
    denied: int
    rejection_rate: float


@dataclass(frozen=True)
class SimulationReport:
    """Per-request decisions plus aggregate rejection statistics."""

    decisions: tuple[Decision, ...]
    stats: SimulationStats


# ---------------------------------------------------------------------------
# validation helpers
# ---------------------------------------------------------------------------


def _as_number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number")
    as_float = float(value)
    if not math.isfinite(as_float):
        raise ValueError(f"{name} must be finite")
    return as_float


def _positive(name: str, value: object) -> Decimal:
    as_float = _as_number(name, value)
    if as_float <= 0.0:
        raise ValueError(f"{name} must be positive")
    return _dec(as_float)


def _timestamp(value: object) -> float:
    return _as_number("timestamp_s", value)


def _dec(value: float) -> Decimal:
    """Exact decimal value of the shortest round-trip repr of a float."""
    return Decimal(repr(float(value)))


def _ceil_float(value: Decimal) -> float:
    """Smallest float that is >= ``value`` (value must be representable as a float range)."""
    candidate = float(value)
    if not math.isfinite(candidate):
        raise ValueError("retry_after_s is out of range")
    if _dec(candidate) < value:
        candidate = math.nextafter(candidate, math.inf)
    return candidate


def _retry_from_target(now: float, target: Decimal) -> float:
    """Return ``retry`` > 0 such that ``now + retry`` (float) is >= ``target``."""
    target_float = _ceil_float(target)
    retry = target_float - now
    if retry <= 0.0:
        retry = math.nextafter(0.0, math.inf)
    while now + retry < target_float:
        retry = math.nextafter(retry, math.inf)
    return retry


class _Clock:
    """Tracks the last timestamp and rejects backwards or non-finite time."""

    def __init__(self, start_s: float) -> None:
        self._last: float = _timestamp(start_s)

    @property
    def last(self) -> float:
        return self._last

    def check(self, timestamp_s: object) -> float:
        now = _timestamp(timestamp_s)
        if now < self._last:
            raise ValueError("timestamps must be non-decreasing")
        self._last = now
        return now


# ---------------------------------------------------------------------------
# limiters
# ---------------------------------------------------------------------------


class TokenBucket:
    """Token bucket: refills at ``rate_per_s`` up to ``capacity`` tokens.

    Each request costs one token.  The bucket starts full at ``start_s``, so an
    idle client can burst up to ``capacity`` requests at once.  ``capacity``
    must be at least one token so that a denied request can always be retried.
    """

    def __init__(self, rate_per_s: Number, capacity: Number, start_s: Number = 0.0) -> None:
        self._rate = _positive("rate_per_s", rate_per_s)
        cap_float = _as_number("capacity", capacity)
        if cap_float < 1.0:
            raise ValueError("capacity must be at least 1 token")
        self._capacity = _dec(cap_float)
        self._clock = _Clock(start_s)
        self._tokens = self._capacity
        self._last = _dec(self._clock.last)

    def try_acquire(self, timestamp_s: Number) -> Decision:
        now = self._clock.check(timestamp_s)
        now_dec = _dec(now)
        self._tokens = min(self._capacity, self._tokens + self._rate * (now_dec - self._last))
        self._last = now_dec
        if self._tokens >= 1:
            self._tokens -= 1
            return Decision(now, True, 0.0, float(self._tokens))
        deficit = 1 - self._tokens
        with localcontext() as ctx:
            ctx.prec = _PREC
            wait_until = now_dec + deficit / self._rate
            retry = _retry_from_target(now, wait_until)
        return Decision(now, False, retry, float(self._tokens))


class SlidingWindowCounter:
    """Sliding-window counter over two fixed windows of ``window_s`` seconds.

    The estimated load at time ``t`` is ``previous * overlap + current`` where
    ``current`` counts admissions in the window containing ``t``, ``previous``
    counts admissions in the window before it, and ``overlap`` is the share of
    the previous window that still lies within the last ``window_s`` seconds.
    A request is admitted while ``estimate + 1 <= limit``.
    """

    def __init__(self, limit: int, window_s: Number, start_s: Number = 0.0) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError("limit must be an integer")
        if limit < 1:
            raise ValueError("limit must be at least 1")
        self._limit = limit
        self._window = _positive("window_s", window_s)
        self._clock = _Clock(start_s)
        self._index = self._window_index(_dec(self._clock.last))
        self._current = 0
        self._previous = 0

    def _window_index(self, t: Decimal) -> int:
        with localcontext() as ctx:
            ctx.prec = _PREC
            return int((t / self._window).to_integral_value(rounding=ROUND_FLOOR))

    def _advance(self, t: Decimal) -> None:
        index = self._window_index(t)
        if index > self._index:
            self._previous = self._current if index == self._index + 1 else 0
            self._current = 0
            self._index = index

    def _estimate(self, t: Decimal) -> Decimal:
        start = self._window * self._index
        with localcontext() as ctx:
            ctx.prec = _PREC
            overlap = 1 - (t - start) / self._window
            return self._previous * overlap + self._current

    def _next_admission(self) -> Decimal:
        """Earliest exact time at or after the current window when a request fits."""
        headroom = Decimal(self._limit - self._current - 1)
        with localcontext() as ctx:
            ctx.prec = _PREC
            start = self._window * self._index
            if headroom >= 0 and self._previous > headroom:
                offset = self._window * (1 - headroom / self._previous)
                if offset < self._window:
                    return start + offset
            # Next window: its previous count is this window's current count.
            next_start = self._window * (self._index + 1)
            nxt_headroom = Decimal(self._limit - 1)
            if self._current > nxt_headroom:
                offset = self._window * (1 - nxt_headroom / self._current)
                return next_start + offset
            return next_start

    def try_acquire(self, timestamp_s: Number) -> Decision:
        now = self._clock.check(timestamp_s)
        now_dec = _dec(now)
        self._advance(now_dec)
        estimate = self._estimate(now_dec)
        if estimate + 1 <= self._limit:
            self._current += 1
            remaining = max(0.0, float(self._limit) - float(estimate + 1))
            return Decision(now, True, 0.0, remaining)
        with localcontext() as ctx:
            ctx.prec = _PREC
            target = self._next_admission()
        retry = _retry_from_target(now, target)
        remaining = max(0.0, float(self._limit) - float(estimate))
        return Decision(now, False, retry, remaining)


# ---------------------------------------------------------------------------
# trace simulation
# ---------------------------------------------------------------------------


def simulate(limiter: Union[TokenBucket, SlidingWindowCounter], timestamps: Iterable[Number]) -> SimulationReport:
    """Run a trace of request timestamps through ``limiter``.

    The whole trace is validated (finite, non-decreasing) before any request is
    applied, so a malformed trace raises ``ValueError`` without partial results.
    Each timestamp is one request costing one token / one admission.
    """
    trace = [_timestamp(t) for t in timestamps]
    for earlier, later in zip(trace, trace[1:]):
        if later < earlier:
            raise ValueError("timestamps must be non-decreasing")
    if trace and trace[0] < limiter._clock.last:
        raise ValueError("timestamps must be non-decreasing")
    decisions = tuple(limiter.try_acquire(t) for t in trace)
    total = len(decisions)
    allowed = sum(1 for d in decisions if d.allowed)
    denied = total - allowed
    rate = denied / total if total else 0.0
    return SimulationReport(decisions, SimulationStats(total, allowed, denied, rate))

