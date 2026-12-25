"""Simulate token-bucket and sliding-window-counter rate limits for API quotas.

Model
-----
Every request costs exactly one unit and happens at a caller-supplied
timestamp in seconds; no clock is read.  Timestamps must never decrease
(equal timestamps form a burst).

:class:`TokenBucket` starts full, refills continuously at ``refill_rate``
tokens per second up to ``capacity`` and spends one token per allowed request.

:class:`SlidingWindowCounter` counts allowed requests in fixed windows aligned
to multiples of ``window_s`` from timestamp zero, and estimates the usage of
the sliding window as::

    previous_count * (1 - elapsed_in_window / window_s) + current_count

A request is allowed when that estimate plus one does not exceed ``limit``.
Denied requests consume no quota in either limiter.

Precision
---------
Each number is read as the shortest decimal that round-trips its float (so
``0.1`` means exactly one tenth) and all state is exact rational arithmetic.
``retry_after_s`` is rounded up, so that ``timestamp + retry_after_s`` is late
enough to be allowed if no other request is made first.  It is ``0.0`` for
allowed requests and ``math.inf`` when the request can never succeed
(a capacity or limit below one) or the wait is too large for a float.

Deliberate limits
-----------------
Numbers must be ``int`` or ``float`` (not ``bool``, ``Decimal`` or
``Fraction``), finite, and, for integers, exactly representable as a float.
Request costs other than one and empty traces are not supported.  Wrong types
raise ``TypeError``; bad values raise ``ValueError``.  The result records are
outputs of this module and do not validate their fields.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Set
from dataclasses import dataclass
from fractions import Fraction

__all__ = [
    "Decision",
    "RejectionStats",
    "SimulationResult",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate",
]


def _to_float(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be an int or float, got {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError:
        raise ValueError(f"{name} is too large for a float") from None
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    if isinstance(value, int) and number != value:
        raise ValueError(f"{name} is not exactly representable as a float")
    return number


def _positive(name: str, value: object) -> float:
    number = _to_float(name, value)
    if number <= 0:
        raise ValueError(f"{name} must be positive")
    return number


def _exact(number: float) -> Fraction:
    return Fraction(repr(number))


def _retry_after(now: float, ready: Fraction) -> float:
    """Return the delay from ``now`` until ``ready``, rounded up."""
    try:
        target = float(ready)
    except OverflowError:
        return math.inf
    while math.isfinite(target) and _exact(target) < ready:
        target = math.nextafter(target, math.inf)
    if not math.isfinite(target):
        return math.inf
    delay = target - now
    # Step by the delay's own spacing: a smaller step could round away to nothing.
    while now + delay < target:
        delay = math.nextafter(delay, math.inf)
    return delay


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``remaining`` is the quota left after the decision: tokens in the bucket,
    or ``limit`` minus the estimated window usage (never below zero).
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class RejectionStats:
    """Aggregate counts over one simulated trace."""

    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    longest_rejection_streak: int
    max_retry_after_s: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions, in trace order, and their aggregate stats."""

    decisions: tuple[Decision, ...]
    stats: RejectionStats


class TokenBucket:
    """Token-bucket limiter that starts full."""

    def __init__(self, capacity: float, refill_rate: float) -> None:
        """Create a bucket.

        Raises ``TypeError`` for non-numbers and ``ValueError`` for values
        that are not positive and finite.
        """
        self._capacity = _exact(_positive("capacity", capacity))
        self._rate = _exact(_positive("refill_rate", refill_rate))
        self._tokens = self._capacity
        self._last: float | None = None

    def allow(self, timestamp: float) -> Decision:
        """Decide one request at ``timestamp``.

        Raises ``TypeError`` for a non-number and ``ValueError`` for a
        non-finite or decreasing timestamp; state is then unchanged.
        """
        now = _to_float("timestamp", timestamp)
        if self._last is not None:
            if now < self._last:
                raise ValueError("timestamp must not decrease")
            refill = (_exact(now) - _exact(self._last)) * self._rate
            self._tokens = min(self._capacity, self._tokens + refill)
        self._last = now
        allowed = self._tokens >= 1
        retry = 0.0
        if allowed:
            self._tokens -= 1
        elif self._capacity < 1:
            retry = math.inf
        else:
            retry = _retry_after(now, _exact(now) + (1 - self._tokens) / self._rate)
        return Decision(now, allowed, retry, float(self._tokens))


class SlidingWindowCounter:
    """Sliding-window-counter limiter over two aligned fixed windows."""

    def __init__(self, limit: float, window_s: float) -> None:
        """Create a limiter of ``limit`` requests per ``window_s`` seconds.

        Raises ``TypeError`` for non-numbers and ``ValueError`` for values
        that are not positive and finite.
        """
        self._limit = _exact(_positive("limit", limit))
        self._window = _exact(_positive("window_s", window_s))
        self._index = 0
        self._previous = 0
        self._current = 0
        self._last: float | None = None

    def allow(self, timestamp: float) -> Decision:
        """Decide one request at ``timestamp``.

        Raises ``TypeError`` for a non-number and ``ValueError`` for a
        non-finite or decreasing timestamp; state is then unchanged.
        """
        now = _to_float("timestamp", timestamp)
        if self._last is not None and now < self._last:
            raise ValueError("timestamp must not decrease")
        exact_now = _exact(now)
        index = math.floor(exact_now / self._window)
        if self._last is None or index > self._index + 1:
            self._previous, self._current = 0, 0
        elif index == self._index + 1:
            self._previous, self._current = self._current, 0
        self._index = index
        self._last = now
        elapsed = exact_now - index * self._window
        usage = self._previous * (1 - elapsed / self._window) + self._current
        allowed = usage + 1 <= self._limit
        retry = 0.0
        if allowed:
            self._current += 1
            usage += 1
        elif self._limit < 1:
            retry = math.inf
        else:
            retry = _retry_after(now, self._ready_time())
        remaining = max(Fraction(0), self._limit - usage)
        return Decision(now, allowed, retry, float(remaining))

    def _ready_time(self) -> Fraction:
        """Return when a denied request would fit (requires ``limit >= 1``)."""
        room = self._limit - 1
        start = self._index * self._window
        if self._current <= room:
            # Only the previous window's weight has to decay far enough.
            share = (room - self._current) / self._previous
        else:
            # This window is too full: it must decay as the previous one.
            start += self._window
            share = room / self._current
        return start + self._window * (1 - share)


def simulate(
    limiter: TokenBucket | SlidingWindowCounter, timestamps: Iterable[float]
) -> SimulationResult:
    """Run a request trace through ``limiter``, updating its state.

    ``timestamps`` is a non-empty, finite, ordered iterable of non-decreasing
    numbers, none earlier than the limiter's last request.  The whole trace is
    validated first, so an invalid trace leaves the limiter unchanged.

    Raises ``TypeError`` for another limiter type, for a trace that is not an
    ordered iterable (strings, bytes, mappings and sets are refused) or for a
    non-number entry, and ``ValueError`` for an empty, non-finite or
    decreasing trace.
    """
    if not isinstance(limiter, (TokenBucket, SlidingWindowCounter)):
        raise TypeError(
            "limiter must be a TokenBucket or SlidingWindowCounter, "
            f"got {type(limiter).__name__}"
        )
    unordered = (str, bytes, bytearray, Mapping, Set)
    if isinstance(timestamps, unordered) or not isinstance(timestamps, Iterable):
        raise TypeError(
            f"timestamps must be an ordered iterable, got {type(timestamps).__name__}"
        )
    trace = [
        _to_float(f"timestamps[{position}]", value)
        for position, value in enumerate(timestamps)
    ]
    if not trace:
        raise ValueError("timestamps must not be empty")
    previous = limiter._last
    for position, now in enumerate(trace):
        if previous is not None and now < previous:
            raise ValueError(f"timestamps[{position}] must not decrease")
        previous = now

    decisions = tuple(limiter.allow(now) for now in trace)
    rejected = streak = longest = 0
    for decision in decisions:
        streak = 0 if decision.allowed else streak + 1
        rejected += not decision.allowed
        longest = max(longest, streak)
    stats = RejectionStats(
        total=len(decisions),
        allowed=len(decisions) - rejected,
        rejected=rejected,
        rejection_rate=rejected / len(decisions),
        longest_rejection_streak=longest,
        max_retry_after_s=max(decision.retry_after_s for decision in decisions),
    )
    return SimulationResult(decisions, stats)
