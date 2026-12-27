"""Deterministic token-bucket and sliding-window-counter rate-limit simulators.

Time is always supplied explicitly as finite, non-negative float seconds and
must be non-decreasing across calls; nothing reads the wall clock.

Arithmetic is carried out in exact rationals built from the shortest decimal
representation of each float (``repr``).  This keeps refill arithmetic exact
(ten refills of 0.1 add up to one whole token) and makes the retry-after value
exact: a request retried after exactly ``retry_after_s`` seconds (computed in
float arithmetic as ``t + retry_after_s``) is admitted.

Invalid parameters, non-finite values, negative or decreasing timestamps and
costs that can never be admitted raise ``ValueError`` (fail-closed).

``TokenBucket`` holds up to ``capacity`` tokens and refills at ``rate_per_s``
tokens per second.  ``SlidingWindowCounter`` admits at most ``limit`` requests
over a sliding window of ``window_s`` seconds, estimated from two fixed windows:
``previous * overlap + current`` where ``overlap`` is the share of the previous
window that still lies inside the sliding window.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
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

Number = Union[int, float]
Request = Union[Number, tuple[Number, Number]]
_MAX_RETRY_ITERATIONS = 1000


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``retry_after_s`` is 0.0 for admitted requests and strictly positive for
    denied ones.  ``remaining`` is the budget left after the decision (tokens
    for a token bucket, admissions for a sliding window).
    """

    time_s: float
    cost: float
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
    max_retry_after_s: float


@dataclass(frozen=True)
class SimulationResult:
    decisions: tuple[Decision, ...]
    stats: RejectionStats


def _number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _positive(name: str, value: object) -> float:
    result = _number(name, value)
    if result <= 0.0:
        raise ValueError(f"{name} must be positive")
    return result


def _exact(value: float) -> Fraction:
    """Exact rational of the shortest decimal representation of ``value``."""
    return Fraction(repr(float(value)))


def _timestamp(t: object, previous: float | None) -> float:
    result = _number("time_s", t)
    if result < 0.0:
        raise ValueError("time_s must be non-negative")
    if previous is not None and result < previous:
        raise ValueError("time_s must be non-decreasing")
    return result


def _delay_reaching(now_s: float, arrival: float) -> float:
    """Float delay ``d`` with ``now_s + d >= arrival`` in float arithmetic (close to minimal)."""
    delay = arrival - now_s
    while now_s + delay < arrival:
        delay = math.nextafter(delay, math.inf)
    return delay


def _retry_after(
    now_s: float, target: Fraction, admitted_at: Callable[[float], bool]
) -> float:
    """Smallest float delay at which ``admitted_at`` holds.

    The check is performed on ``now_s + delay`` in float arithmetic, exactly as a
    caller retrying after ``retry_after_s`` would compute it.  The result is
    always strictly positive because the request is denied at ``now_s``.
    """
    delay = max(0.0, float(target - _exact(now_s)))
    for _ in range(_MAX_RETRY_ITERATIONS):
        arrival = now_s + delay
        if admitted_at(arrival):
            return delay
        delay = _delay_reaching(now_s, math.nextafter(arrival, math.inf))
    raise RuntimeError("could not compute a retry-after time")


class TokenBucket:
    """Token bucket starting full at ``start_s``.

    Each request consumes ``cost`` tokens (default 1).  Requests costing more
    than ``capacity`` can never be admitted and are rejected with ValueError.
    """

    def __init__(
        self, rate_per_s: Number, capacity: Number, start_s: Number = 0.0
    ) -> None:
        self._rate = _exact(_positive("rate_per_s", rate_per_s))
        self._capacity = _exact(_positive("capacity", capacity))
        start = _timestamp(start_s, None)
        self._last = _exact(start)
        self._last_s = start
        self._tokens = self._capacity

    def _tokens_at(self, t: Fraction) -> Fraction:
        refilled = self._tokens + self._rate * (t - self._last)
        return min(self._capacity, refilled)

    def try_acquire(self, time_s: Number, cost: Number = 1) -> Decision:
        t = _timestamp(time_s, self._last_s)
        needed = _exact(_positive("cost", cost))
        if needed > self._capacity:
            raise ValueError("cost exceeds bucket capacity")
        te = _exact(t)
        self._tokens = self._tokens_at(te)
        self._last = te
        self._last_s = t

        if self._tokens >= needed:
            self._tokens -= needed
            return Decision(t, float(needed), True, 0.0, float(self._tokens))

        target = te + (needed - self._tokens) / self._rate
        retry = _retry_after(
            t, target, lambda arrival: self._tokens_at(_exact(arrival)) >= needed
        )
        return Decision(t, float(needed), False, retry, float(self._tokens))


class SlidingWindowCounter:
    """Approximate sliding-window limiter over two fixed windows.

    The estimate at time ``t`` is ``previous * overlap + current`` where
    ``overlap`` is the fraction of the previous fixed window still inside the
    sliding window.  A request of ``cost`` is admitted when
    ``estimate + cost <= limit``.  Only admitted cost is counted.
    """

    def __init__(self, limit: int, window_s: Number, start_s: Number = 0.0) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("limit must be a positive integer")
        self._limit = Fraction(limit)
        self._window = _exact(_positive("window_s", window_s))
        start = _timestamp(start_s, None)
        self._index = math.floor(_exact(start) / self._window)
        self._prev = Fraction(0)
        self._cur = Fraction(0)
        self._last_s = start

    def _estimate(self, t: Fraction) -> Fraction:
        index = math.floor(t / self._window)
        if index == self._index:
            prev, cur = self._prev, self._cur
        elif index == self._index + 1:
            prev, cur = self._cur, Fraction(0)
        else:
            prev, cur = Fraction(0), Fraction(0)
        offset = t - index * self._window
        overlap = 1 - offset / self._window
        return prev * overlap + cur

    def try_acquire(self, time_s: Number, cost: Number = 1) -> Decision:
        t = _timestamp(time_s, self._last_s)
        needed = _exact(_positive("cost", cost))
        if needed > self._limit:
            raise ValueError("cost exceeds window limit")
        te = _exact(t)
        index = math.floor(te / self._window)
        if index > self._index:
            self._prev = self._cur if index == self._index + 1 else Fraction(0)
            self._cur = Fraction(0)
            self._index = index
        self._last_s = t

        threshold = self._limit - needed
        estimate = self._estimate(te)
        if estimate <= threshold:
            self._cur += needed
            after = self._estimate(te)
            return Decision(
                t, float(needed), True, 0.0, float(self._limit - after)
            )

        target = self._earliest_admit(threshold)
        retry = _retry_after(
            t, target, lambda arrival: self._estimate(_exact(arrival)) <= threshold
        )
        return Decision(
            t, float(needed), False, retry, float(self._limit - estimate)
        )

    def _earliest_admit(self, threshold: Fraction) -> Fraction:
        """Earliest exact time at which the estimate is at most ``threshold``.

        Called only while the current window is active and the estimate
        currently exceeds ``threshold``.
        """
        start = self._index * self._window
        slack = threshold - self._cur
        if slack >= 0 and self._prev > 0:
            # prev * (1 - offset / W) <= slack  ->  offset >= W * (1 - slack / prev)
            offset = self._window * (1 - slack / self._prev)
            if offset < self._window:
                return start + offset
        if self._cur <= threshold:
            return start + self._window
        return start + 2 * self._window


@dataclass(frozen=True)
class _Request:
    time_s: float
    cost: Number


def _normalize(requests: Iterable[Request]) -> list[_Request]:
    result: list[_Request] = []
    previous: float | None = None
    for item in requests:
        if isinstance(item, tuple):
            if len(item) != 2:
                raise ValueError("request tuples must be (time_s, cost)")
            time_value, cost = item
        else:
            time_value, cost = item, 1
        t = _timestamp(time_value, previous)
        previous = t
        result.append(_Request(t, cost))
    return result


def simulate(
    limiter: TokenBucket | SlidingWindowCounter,
    requests: Iterable[Request],
) -> SimulationResult:
    """Replay a trace of requests through ``limiter``.

    ``requests`` yields either bare timestamps (cost 1) or ``(time_s, cost)``
    pairs.  Timestamps must be finite, non-negative and non-decreasing;
    otherwise ValueError is raised before any decision is made.
    """
    trace = _normalize(requests)
    decisions = tuple(limiter.try_acquire(r.time_s, r.cost) for r in trace)
    total = len(decisions)
    denied = sum(1 for d in decisions if not d.allowed)
    stats = RejectionStats(
        total=total,
        allowed=total - denied,
        denied=denied,
        rejection_rate=(denied / total) if total else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
    return SimulationResult(decisions=decisions, stats=stats)
