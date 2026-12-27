"""Deterministic token-bucket and sliding-window-counter rate-limit simulators.

Time is supplied by the caller as float timestamps in seconds; the wall clock
is never read.  Timestamps may be any finite value (negative included) and
must be non-decreasing; equal timestamps model a burst.

Algorithms
----------
:class:`TokenBucket` starts full, refills continuously at
``refill_rate_per_s`` up to ``capacity`` and spends one token per allowed
request.

:class:`SlidingWindowCounter` uses fixed windows aligned to multiples of
``window_s`` from timestamp zero and estimates the sliding count as::

    previous * (1 - elapsed_in_current / window_s) + current

A request is allowed when ``estimate + 1 <= limit``.

Denied requests consume nothing under either algorithm.

Precision
---------
Each number is read as the shortest decimal that round-trips to its float
(``0.1`` means exactly one tenth) and all arithmetic then uses
:class:`fractions.Fraction`, so no rounding error accumulates.

Deliberate limits
-----------------
* Every request costs exactly one unit.
* Numbers must be ``int`` or ``float`` (not ``bool``) and are converted to
  ``float``; ``Decimal`` and ``Fraction`` are not accepted.
* A capacity or limit below 1 is valid but can never admit a request, so
  ``retry_after_s`` is ``math.inf``.  It is also ``math.inf`` when the retry
  time is too large to represent as a float.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Set
from dataclasses import dataclass
from fractions import Fraction

__all__ = [
    "Decision",
    "RateLimitTypeError",
    "SimulationResult",
    "SlidingWindowCounter",
    "TokenBucket",
]


class RateLimitTypeError(TypeError, ValueError):
    """An argument has the wrong type (catchable as ``ValueError`` too)."""


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``retry_after_s`` is ``0.0`` for allowed requests; for denied ones,
    retrying at ``timestamp + retry_after_s`` succeeds if no other request is
    admitted first.  ``remaining`` is the tokens (or window headroom) left
    after this decision and may be fractional.
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions and aggregate statistics for one trace."""

    decisions: tuple[Decision, ...]
    total_requests: int
    allowed_requests: int
    rejected_requests: int
    rejection_rate: float
    max_retry_after_s: float
    longest_rejection_streak: int


def _number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RateLimitTypeError(f"{name} must be an int or float, got {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError:
        raise ValueError(f"{name} is too large for a float") from None
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {number!r}")
    return number


def _positive(name: str, value: object) -> float:
    number = _number(name, value)
    if number <= 0:
        raise ValueError(f"{name} must be positive, got {number!r}")
    return number


def _exact(value: float) -> Fraction:
    return Fraction(repr(value))


def _retry_after(now: float, ready: Fraction) -> float:
    """Return a float delay such that ``now + delay`` is not before ``ready``."""
    try:
        target = float(ready)
    except OverflowError:
        return math.inf
    while math.isfinite(target) and _exact(target) < ready:
        target = math.nextafter(target, math.inf)
    if not math.isfinite(target):
        return math.inf
    delay = target - now
    while now + delay < target:
        delay = math.nextafter(delay, math.inf)
    return delay


class _Limiter:
    """Shared timestamp validation and trace simulation."""

    def __init__(self) -> None:
        self._last: float | None = None

    def allow(self, timestamp: float) -> Decision:
        """Decide one request arriving at ``timestamp`` and update state.

        Raises :class:`RateLimitTypeError` if ``timestamp`` is not an int or
        float, and ``ValueError`` if it is not finite or is earlier than the
        previous request.  State is unchanged when an error is raised.
        """
        now = _number("timestamp", timestamp)
        if self._last is not None and now < self._last:
            raise ValueError(f"timestamp {now!r} is earlier than previous {self._last!r}")
        decision = self._decide(now)
        self._last = now
        return decision

    def simulate(self, timestamps: Iterable[float]) -> SimulationResult:
        """Decide every request in a trace, continuing from the current state.

        The whole trace is validated before any state changes.  Statistics
        cover only this trace.  Raises :class:`RateLimitTypeError` for a
        non-iterable, a string, bytes, mapping or set, or a non-numeric item,
        and ``ValueError`` for an empty trace, a non-finite item or
        timestamps that decrease (also relative to earlier requests).
        """
        if isinstance(timestamps, (str, bytes, bytearray, Mapping, Set)) or not isinstance(
            timestamps, Iterable
        ):
            raise RateLimitTypeError(
                f"timestamps must be an ordered iterable, got {type(timestamps).__name__}"
            )
        trace = [_number(f"timestamps[{i}]", item) for i, item in enumerate(timestamps)]
        if not trace:
            raise ValueError("timestamps must not be empty")
        previous = self._last
        for index, now in enumerate(trace):
            if previous is not None and now < previous:
                raise ValueError(f"timestamps[{index}] is earlier than {previous!r}")
            previous = now

        decisions = tuple(self.allow(now) for now in trace)
        rejected = 0
        streak = 0
        longest = 0
        for decision in decisions:
            if decision.allowed:
                streak = 0
            else:
                rejected += 1
                streak += 1
                longest = max(longest, streak)
        return SimulationResult(
            decisions=decisions,
            total_requests=len(decisions),
            allowed_requests=len(decisions) - rejected,
            rejected_requests=rejected,
            rejection_rate=rejected / len(decisions),
            max_retry_after_s=max(d.retry_after_s for d in decisions),
            longest_rejection_streak=longest,
        )

    def _decide(self, now: float) -> Decision:
        raise NotImplementedError


class TokenBucket(_Limiter):
    """Token bucket that starts full."""

    def __init__(self, capacity: float, refill_rate_per_s: float) -> None:
        """Create a bucket.

        Both arguments must be positive finite numbers.  Raises
        :class:`RateLimitTypeError` for wrong types and ``ValueError``
        otherwise.
        """
        super().__init__()
        self._capacity = _exact(_positive("capacity", capacity))
        self._rate = _exact(_positive("refill_rate_per_s", refill_rate_per_s))
        self._tokens = self._capacity

    def _decide(self, now: float) -> Decision:
        if self._last is not None:
            refill = (_exact(now) - _exact(self._last)) * self._rate
            self._tokens = min(self._capacity, self._tokens + refill)
        allowed = self._tokens >= 1
        retry = 0.0
        if allowed:
            self._tokens -= 1
        elif self._capacity < 1:
            retry = math.inf
        else:
            retry = _retry_after(now, _exact(now) + (1 - self._tokens) / self._rate)
        return Decision(now, allowed, retry, float(self._tokens))


class SlidingWindowCounter(_Limiter):
    """Approximate sliding window built from two fixed-window counters."""

    def __init__(self, limit: float, window_s: float) -> None:
        """Create a counter admitting about ``limit`` requests per ``window_s``.

        Both arguments must be positive finite numbers.  Raises
        :class:`RateLimitTypeError` for wrong types and ``ValueError``
        otherwise.
        """
        super().__init__()
        self._limit = _exact(_positive("limit", limit))
        self._window = _exact(_positive("window_s", window_s))
        self._index = 0
        self._current = 0
        self._previous = 0

    def _decide(self, now: float) -> Decision:
        exact_now = _exact(now)
        index = math.floor(exact_now / self._window)
        if index != self._index:
            self._previous = self._current if index == self._index + 1 else 0
            self._current = 0
            self._index = index
        start = index * self._window
        weight = 1 - (exact_now - start) / self._window
        estimate = self._previous * weight + self._current
        allowed = estimate + 1 <= self._limit
        retry = 0.0
        if allowed:
            self._current += 1
            estimate += 1
        elif self._limit < 1:
            retry = math.inf
        else:
            retry = _retry_after(now, self._ready_at(start))
        remaining = max(Fraction(0), self._limit - estimate)
        return Decision(now, allowed, retry, float(remaining))

    def _ready_at(self, start: Fraction) -> Fraction:
        """Earliest time a denied request would fit; requires ``limit >= 1``."""
        room = self._limit - 1
        if self._current <= room:
            # The previous window's weight has to decay far enough.
            share = (room - self._current) / self._previous
            return start + self._window * (1 - share)
        # The current count alone is too high: wait into the next window.
        return start + self._window + self._window * (1 - room / self._current)
