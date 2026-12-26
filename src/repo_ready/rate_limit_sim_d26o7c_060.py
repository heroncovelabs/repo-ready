"""Deterministic token-bucket and sliding-window-counter rate-limit simulators.

Both limiters are driven only by caller-supplied timestamps in seconds; the
wall clock is never read.  Each request costs exactly one unit.

Numbers may be ``int`` or ``float`` (``bool`` is rejected) and must be finite.
They are converted to ``float`` and then read as the shortest decimal that
round-trips (``0.1`` means exactly one tenth), so refill arithmetic is exact
and free of accumulated rounding error.

Timestamps may be negative or repeated, but must never decrease for a given
limiter.  Sliding windows are aligned to multiples of ``window_s`` counted from
timestamp ``0``; rejected requests are not counted.

A denied request reports ``retry_after_s``: a delay such that a request at
``timestamp + retry_after_s`` is admitted if nothing else is admitted first.
It is ``math.inf`` when no such finite ``float`` exists, including when the
capacity or limit is below one request.

Invalid values raise ``ValueError``.  Wrong types raise
:class:`RateLimitTypeError`, which is both a ``TypeError`` and a ``ValueError``.

Deliberate limits: there are no weighted (multi-unit) requests, and limiters
are not thread-safe.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction


class RateLimitTypeError(TypeError, ValueError):
    """An argument has the wrong type."""


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``retry_after_s`` is ``0.0`` for admitted requests.  ``remaining`` is the
    possibly fractional capacity left after this decision.
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions and aggregate rejection statistics for one trace.

    ``rejection_rate`` is ``rejected / total`` and ``max_retry_after_s`` is
    ``0.0`` when nothing was rejected.
    """

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


class TokenBucket:
    """Token bucket that starts full and refills continuously."""

    def __init__(self, capacity: float, refill_rate: float) -> None:
        """Create a bucket of ``capacity`` tokens refilled at ``refill_rate``/s.

        Raises ``ValueError`` if either is not positive and finite, and
        :class:`RateLimitTypeError` if either is not an ``int`` or ``float``.
        """
        self._capacity = _positive("capacity", capacity)
        self._rate = _positive("refill_rate", refill_rate)
        self._tokens = self._capacity
        self._last: float | None = None

    def allow(self, timestamp: float) -> Decision:
        """Decide one request made at ``timestamp`` seconds.

        Raises ``ValueError`` if ``timestamp`` is not finite or precedes the
        previous one, and :class:`RateLimitTypeError` if it is not a number.
        A call that raises leaves the limiter unchanged.
        """
        now = _timestamp("timestamp", timestamp, self._last)
        if self._last is not None:
            refill = (_exact(now) - _exact(self._last)) * self._rate
            self._tokens = min(self._capacity, self._tokens + refill)
        self._last = now

        allowed = self._tokens >= 1
        retry_after = 0.0
        if allowed:
            self._tokens -= 1
        elif self._capacity < 1:
            retry_after = math.inf
        else:
            target = _exact(now) + (1 - self._tokens) / self._rate
            retry_after = _delay_until(now, target)
        return Decision(now, allowed, retry_after, float(self._tokens))


class SlidingWindowCounter:
    """Sliding-window counter that weights the previous fixed window.

    The estimated usage is ``previous * (1 - elapsed / window_s) + current``;
    a request is admitted when that estimate plus one does not exceed ``limit``.
    """

    def __init__(self, limit: float, window_s: float) -> None:
        """Allow about ``limit`` requests per ``window_s`` seconds.

        Raises ``ValueError`` if either is not positive and finite, and
        :class:`RateLimitTypeError` if either is not an ``int`` or ``float``.
        """
        self._limit = _positive("limit", limit)
        self._window = _positive("window_s", window_s)
        self._index = 0
        self._previous = 0
        self._current = 0
        self._last: float | None = None

    def allow(self, timestamp: float) -> Decision:
        """Decide one request made at ``timestamp`` seconds.

        Raises ``ValueError`` if ``timestamp`` is not finite or precedes the
        previous one, and :class:`RateLimitTypeError` if it is not a number.
        A call that raises leaves the limiter unchanged.
        """
        now = _timestamp("timestamp", timestamp, self._last)
        index = math.floor(_exact(now) / self._window)
        if index != self._index:
            self._previous = self._current if index == self._index + 1 else 0
            self._current = 0
            self._index = index
        self._last = now

        elapsed = _exact(now) - index * self._window
        estimate = self._previous * (1 - elapsed / self._window) + self._current
        allowed = estimate + 1 <= self._limit
        retry_after = 0.0
        if allowed:
            self._current += 1
            estimate += 1
        elif self._limit < 1:
            retry_after = math.inf
        else:
            retry_after = _delay_until(now, self._admission_time())
        remaining = max(Fraction(0), self._limit - estimate)
        return Decision(now, allowed, retry_after, float(remaining))

    def _admission_time(self) -> Fraction:
        """Return the exact earliest time a just-denied request would fit."""
        room = self._limit - 1
        start = self._index * self._window
        if self._current <= room:
            # The previous window's weight must decay within this window.
            fraction = 1 - (room - self._current) / self._previous
        else:
            # The current count must first become the previous window.
            start += self._window
            fraction = 1 - room / self._current
        return start + fraction * self._window


def simulate(
    limiter: TokenBucket | SlidingWindowCounter,
    timestamps: Sequence[float],
) -> SimulationResult:
    """Run a request trace through ``limiter`` and summarise the outcome.

    The limiter keeps its state, so successive calls continue one simulation;
    statistics cover only this call.  The whole trace is validated before any
    request is processed, so an invalid trace leaves ``limiter`` unchanged.

    Raises ``ValueError`` if the trace is empty, holds a non-finite value,
    decreases, or starts before the limiter's latest timestamp.  Raises
    :class:`RateLimitTypeError` if ``limiter`` is not a supported limiter,
    ``timestamps`` is not a sequence (strings and bytes are refused), or an
    element is not an ``int`` or ``float``.
    """
    if not isinstance(limiter, (TokenBucket, SlidingWindowCounter)):
        raise RateLimitTypeError("limiter must be a TokenBucket or SlidingWindowCounter")
    if isinstance(timestamps, (str, bytes, bytearray)) or not isinstance(timestamps, Sequence):
        raise RateLimitTypeError("timestamps must be a sequence of numbers")
    if len(timestamps) == 0:
        raise ValueError("timestamps must not be empty")

    trace: list[float] = []
    previous = limiter._last
    for position, value in enumerate(timestamps):
        previous = _timestamp(f"timestamps[{position}]", value, previous)
        trace.append(previous)

    decisions = tuple(limiter.allow(now) for now in trace)
    rejected = sum(not decision.allowed for decision in decisions)
    return SimulationResult(
        decisions=decisions,
        total=len(decisions),
        allowed=len(decisions) - rejected,
        rejected=rejected,
        rejection_rate=rejected / len(decisions),
        max_retry_after_s=max(decision.retry_after_s for decision in decisions),
    )


def _number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RateLimitTypeError(f"{name} must be an int or float")
    try:
        number = float(value)
    except OverflowError:
        raise ValueError(f"{name} is too large for a float") from None
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _exact(number: float) -> Fraction:
    return Fraction(repr(number))


def _positive(name: str, value: object) -> Fraction:
    number = _number(name, value)
    if number <= 0:
        raise ValueError(f"{name} must be positive")
    return _exact(number)


def _timestamp(name: str, value: object, previous: float | None) -> float:
    number = _number(name, value)
    if previous is not None and number < previous:
        raise ValueError(f"{name} must not precede the previous timestamp")
    return number


def _delay_until(now: float, target: Fraction) -> float:
    """Return a float delay whose float sum with ``now`` reaches ``target``."""
    try:
        moment = float(target)
    except OverflowError:
        return math.inf
    while math.isfinite(moment) and _exact(moment) < target:
        moment = math.nextafter(moment, math.inf)
    delay = moment - now
    while math.isfinite(now + delay) and _exact(now + delay) < target:
        delay = math.nextafter(delay, math.inf)
    return delay if math.isfinite(now + delay) else math.inf
