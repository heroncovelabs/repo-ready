"""Deterministic rate-limit simulators for API quotas.

:class:`TokenBucket` and :class:`SlidingWindowCounter` are driven only by the
timestamps (in seconds) that the caller passes in; no clock is read.
:func:`simulate` replays a request trace and reports each decision together
with aggregate rejection statistics.

Numbers are read as their shortest decimal form (``0.1`` means exactly one
tenth) and all limiter arithmetic is exact, so refills never drift.  Reported
floats are rounded only on output; ``retry_after_s`` is rounded upwards so that
a request made at ``timestamp + retry_after_s`` is allowed, provided no other
request is made in between.

Deliberate limits:

* every request costs exactly one unit;
* capacities and window limits are integers in ``[1, MAX_CAPACITY]``;
* refill rates are in ``[MIN_RATE, MAX_RATE]`` tokens per second;
* windows last ``[MIN_WINDOW_S, MAX_WINDOW_S]`` seconds and are aligned to
  timestamp zero;
* timestamps are in ``[-MAX_TIMESTAMP, MAX_TIMESTAMP]`` and must never
  decrease (equal timestamps form a burst);
* limiters are not thread-safe.

Wrong argument types raise :class:`InvalidTypeError`, which is both a
``TypeError`` and a ``ValueError``.  Malformed, empty, out-of-range and
non-monotonic values raise ``ValueError``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

MAX_CAPACITY = 1_000_000_000
MIN_RATE = 1e-9
MAX_RATE = 1e9
MIN_WINDOW_S = 1e-6
MAX_WINDOW_S = 1e9
MAX_TIMESTAMP = 1e12


class InvalidTypeError(TypeError, ValueError):
    """An argument has the wrong type."""


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``retry_after_s`` is ``0.0`` for allowed requests.  ``remaining`` is the
    quota left after this decision: tokens in the bucket, or the window limit
    minus the weighted request estimate.  It may be fractional.
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
    """Decisions for a trace, in trace order, and their rejection statistics."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    total_retry_after_s: float
    max_retry_after_s: float


class TokenBucket:
    """Token bucket that starts full and refills continuously.

    ``capacity`` is the burst size and ``refill_rate`` is in tokens per second.
    Raises :class:`InvalidTypeError` for wrong types and ``ValueError`` for
    values outside the module limits.
    """

    def __init__(self, capacity: int, refill_rate: float) -> None:
        self._capacity = _require_capacity("capacity", capacity)
        self._rate = _require_number("refill_rate", refill_rate, MIN_RATE, MAX_RATE)
        self._tokens = Fraction(self._capacity)
        self._last: Fraction | None = None

    def allow(self, timestamp: float) -> Decision:
        """Decide one request made at ``timestamp``.

        Raises :class:`InvalidTypeError` for a non-number and ``ValueError``
        for an out-of-range timestamp or one earlier than the previous call.
        A call that raises leaves the limiter unchanged.
        """
        now = _require_timestamp("timestamp", timestamp, self._last)
        if self._last is not None:
            refilled = self._tokens + (now - self._last) * self._rate
            self._tokens = min(Fraction(self._capacity), refilled)
        self._last = now
        allowed = self._tokens >= 1
        retry_after_s = 0.0
        if allowed:
            self._tokens -= 1
        else:
            ready = now + (1 - self._tokens) / self._rate
            retry_after_s = _retry_after(float(timestamp), ready)
        return Decision(float(timestamp), allowed, retry_after_s, float(self._tokens))


class SlidingWindowCounter:
    """Sliding-window counter over two adjacent fixed windows.

    The request estimate is the current window's count plus the previous
    window's count weighted by the fraction of it still inside the sliding
    window.  A request is allowed when the estimate plus one does not exceed
    ``limit``.  Rejected requests are not counted.

    Raises :class:`InvalidTypeError` for wrong types and ``ValueError`` for
    values outside the module limits.
    """

    def __init__(self, limit: int, window_s: float) -> None:
        self._limit = _require_capacity("limit", limit)
        self._window = _require_number("window_s", window_s, MIN_WINDOW_S, MAX_WINDOW_S)
        self._last: Fraction | None = None
        self._index = 0
        self._current = 0
        self._previous = 0

    def allow(self, timestamp: float) -> Decision:
        """Decide one request made at ``timestamp``.

        Raises :class:`InvalidTypeError` for a non-number and ``ValueError``
        for an out-of-range timestamp or one earlier than the previous call.
        A call that raises leaves the limiter unchanged.
        """
        now = _require_timestamp("timestamp", timestamp, self._last)
        index = math.floor(now / self._window)
        if self._last is not None and index != self._index:
            self._previous = self._current if index == self._index + 1 else 0
            self._current = 0
        self._index = index
        self._last = now

        weight = 1 - (now / self._window - index)
        estimate = self._previous * weight + self._current
        allowed = estimate + 1 <= self._limit
        retry_after_s = 0.0
        if allowed:
            self._current += 1
            estimate += 1
        else:
            retry_after_s = _retry_after(float(timestamp), self._ready_at())
        return Decision(float(timestamp), allowed, retry_after_s, float(self._limit - estimate))

    def _ready_at(self) -> Fraction:
        """Return the earliest time the rejected request would be allowed."""
        room = self._limit - 1 - self._current
        if room >= 0:
            # The previous window's weight must decay until it fits in ``room``.
            return (self._index + 1 - Fraction(room, self._previous)) * self._window
        # The current window is full: it must decay during the next window.
        return (self._index + 2 - Fraction(self._limit - 1, self._current)) * self._window


def simulate(
    limiter: TokenBucket | SlidingWindowCounter,
    timestamps: Sequence[float],
) -> SimulationResult:
    """Replay a non-empty, non-decreasing request trace through ``limiter``.

    The limiter keeps its state, so a later trace continues from this one and
    must not start before it ended.  The whole trace is validated before any
    request is applied.  An empty trace is rejected.

    Raises :class:`InvalidTypeError` if ``limiter`` is not one of the two
    limiters, ``timestamps`` is not a sequence (strings and bytes are not
    accepted) or an entry is not a number, and ``ValueError`` if the trace is
    empty, out of range or not monotonic.
    """
    if not isinstance(limiter, (TokenBucket, SlidingWindowCounter)):
        raise InvalidTypeError("limiter must be a TokenBucket or SlidingWindowCounter")
    if not isinstance(timestamps, Sequence) or isinstance(timestamps, (str, bytes, bytearray)):
        raise InvalidTypeError("timestamps must be a sequence of numbers")
    trace = tuple(timestamps)
    if not trace:
        raise ValueError("timestamps must not be empty")
    previous = limiter._last
    for position, value in enumerate(trace):
        previous = _require_timestamp(f"timestamps[{position}]", value, previous)

    decisions = tuple(limiter.allow(value) for value in trace)
    delays = [decision.retry_after_s for decision in decisions if not decision.allowed]
    return SimulationResult(
        decisions=decisions,
        total=len(decisions),
        allowed=len(decisions) - len(delays),
        rejected=len(delays),
        rejection_rate=len(delays) / len(decisions),
        total_retry_after_s=math.fsum(delays),
        max_retry_after_s=max(delays, default=0.0),
    )


def _exact(value: float) -> Fraction:
    return Fraction(repr(float(value)))


def _require_capacity(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise InvalidTypeError(f"{name} must be an int")
    if not 1 <= value <= MAX_CAPACITY:
        raise ValueError(f"{name} must be between 1 and {MAX_CAPACITY}")
    return int(value)


def _require_number(name: str, value: object, low: float, high: float) -> Fraction:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InvalidTypeError(f"{name} must be an int or float")
    # The chained comparison is false for NaN and never overflows on huge ints.
    if not low <= value <= high:
        raise ValueError(f"{name} must be between {low} and {high}")
    return _exact(value)


def _require_timestamp(name: str, value: object, previous: Fraction | None) -> Fraction:
    now = _require_number(name, value, -MAX_TIMESTAMP, MAX_TIMESTAMP)
    if previous is not None and now < previous:
        raise ValueError(f"{name} must not be earlier than the previous timestamp")
    return now


def _retry_after(timestamp: float, ready: Fraction) -> float:
    """Return a float delay such that ``timestamp + delay`` reaches ``ready``."""
    target = float(ready)
    while _exact(target) < ready:
        target = math.nextafter(target, math.inf)
    delay = target - timestamp
    while timestamp + delay < target:
        delay = math.nextafter(delay, math.inf)
    return delay
