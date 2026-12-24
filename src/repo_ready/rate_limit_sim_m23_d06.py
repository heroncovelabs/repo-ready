"""Deterministic token-bucket and sliding-window-counter rate-limit simulators.

Both limiters are driven only by the timestamps (in seconds) passed to them;
no clock is ever read.  Every request costs exactly one unit of quota, and a
denied request consumes nothing.  Arithmetic is exact (``fractions.Fraction``
over the binary value of each float), so results never accumulate rounding
drift.  Note that this takes floats literally: the float ``0.3`` is slightly
below three times the float ``0.1``.

``retry_after_s`` is ``0.0`` for allowed requests.  For denied requests it is
the delay after which one request would be allowed if no other request were
made first, rounded up so that ``timestamp + retry_after_s`` is never too
early.  It is ``math.inf`` when that moment does not fit in a float.

Deliberate limits:

* Capacities and limits are ``int`` values from 1 to ``MAX_CAPACITY``.
* Rates, window lengths and timestamps are ``int`` or ``float`` (not ``bool``
  or other numeric types) and must be finite as floats.  Timestamps may be
  negative.
* A trace is a non-empty sequence (such as a list or tuple) of non-decreasing
  timestamps; equal timestamps form a burst.  One-shot iterators and unordered
  collections are not accepted.

Wrong types raise ``TypeError``; invalid values raise ``ValueError``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

#: Largest accepted capacity; every integer up to it is exact as a float.
MAX_CAPACITY = 2**53


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``remaining`` is the quota left after the decision; it may be fractional.
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions, in trace order, with aggregate statistics.

    ``rejection_rate`` is ``rejected / total``; ``max_retry_after_s`` is
    ``0.0`` when nothing was rejected.
    """

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


class TokenBucket:
    """Token bucket that starts full and refills continuously up to capacity."""

    def __init__(self, capacity: int, refill_rate_per_s: float) -> None:
        """Create a bucket holding ``capacity`` tokens.

        Raises ``TypeError`` for wrong argument types and ``ValueError`` if
        ``capacity`` is outside 1..``MAX_CAPACITY`` or ``refill_rate_per_s``
        is not positive and finite.
        """
        self._capacity = _require_capacity("capacity", capacity)
        self._rate = _require_positive("refill_rate_per_s", refill_rate_per_s)
        self._tokens = Fraction(self._capacity)
        self._last: float | None = None

    def allow(self, timestamp: float) -> Decision:
        """Decide one request made at ``timestamp`` seconds.

        Raises ``TypeError`` if ``timestamp`` is not a real number and
        ``ValueError`` if it is not finite or precedes the previous request.
        The bucket is unchanged when an error is raised.
        """
        now = _require_timestamp("timestamp", timestamp, self._last)
        if self._last is not None:
            elapsed = Fraction(now) - Fraction(self._last)
            refilled = self._tokens + elapsed * Fraction(self._rate)
            self._tokens = min(Fraction(self._capacity), refilled)
        self._last = now

        if self._tokens >= 1:
            self._tokens -= 1
            return Decision(now, True, 0.0, float(self._tokens))
        ready = Fraction(now) + (1 - self._tokens) / Fraction(self._rate)
        return Decision(now, False, _retry_after(now, ready), float(self._tokens))


class SlidingWindowCounter:
    """Approximate sliding window built from two fixed-window counters.

    Windows are aligned to multiples of ``window_s`` from timestamp zero.  At
    ``elapsed`` seconds into the current window, usage is estimated as
    ``previous * (1 - elapsed / window_s) + current``.  A request is allowed
    when the estimate plus one does not exceed ``limit``.
    """

    def __init__(self, limit: int, window_s: float) -> None:
        """Allow about ``limit`` requests per ``window_s`` seconds.

        Raises ``TypeError`` for wrong argument types and ``ValueError`` if
        ``limit`` is outside 1..``MAX_CAPACITY`` or ``window_s`` is not
        positive and finite.
        """
        self._limit = _require_capacity("limit", limit)
        self._window = _require_positive("window_s", window_s)
        self._index = 0
        self._previous = 0
        self._current = 0
        self._last: float | None = None

    def allow(self, timestamp: float) -> Decision:
        """Decide one request made at ``timestamp`` seconds.

        Raises ``TypeError`` if ``timestamp`` is not a real number and
        ``ValueError`` if it is not finite or precedes the previous request.
        The counter is unchanged when an error is raised.
        """
        now = _require_timestamp("timestamp", timestamp, self._last)
        window = Fraction(self._window)
        index = math.floor(Fraction(now) / window)
        if index != self._index:
            self._previous = self._current if index == self._index + 1 else 0
            self._current = 0
            self._index = index
        self._last = now

        elapsed = Fraction(now) - index * window
        estimate = self._previous * (1 - elapsed / window) + self._current
        if estimate + 1 <= self._limit:
            self._current += 1
            return Decision(now, True, 0.0, float(self._limit - estimate - 1))

        start = index * window
        spare = self._limit - 1 - self._current
        if spare >= 0:
            # The previous window's weight decays enough within this window.
            ready = start + window * (1 - Fraction(spare, self._previous))
        else:
            # This window is full: wait until it has decayed as the previous one.
            ready = start + window + window * Fraction(1, self._current)
        remaining = max(Fraction(0), self._limit - estimate)
        return Decision(now, False, _retry_after(now, ready), float(remaining))


def simulate(
    limiter: TokenBucket | SlidingWindowCounter,
    trace: Sequence[float],
) -> SimulationResult:
    """Run every timestamp in ``trace`` through ``limiter``.

    The limiter keeps its state afterwards, so a later call continues from it.
    The whole trace is validated before any request is applied.

    Raises ``TypeError`` if ``limiter`` is not one of the two limiters, if
    ``trace`` is not a sequence (strings and bytes are refused) or if an entry
    is not a real number.  Raises ``ValueError`` if ``trace`` is empty, an entry
    is not finite, or timestamps decrease, including relative to the limiter's
    previous request.
    """
    if not isinstance(limiter, (TokenBucket, SlidingWindowCounter)):
        raise TypeError("limiter must be a TokenBucket or SlidingWindowCounter")
    if isinstance(trace, (str, bytes, bytearray)) or not isinstance(trace, Sequence):
        raise TypeError("trace must be a sequence of timestamps")
    if len(trace) == 0:
        raise ValueError("trace must not be empty")

    timestamps: list[float] = []
    last = limiter._last
    for position, value in enumerate(trace):
        last = _require_timestamp(f"trace[{position}]", value, last)
        timestamps.append(last)

    decisions = tuple(limiter.allow(timestamp) for timestamp in timestamps)
    rejected = sum(not decision.allowed for decision in decisions)
    return SimulationResult(
        decisions=decisions,
        total=len(decisions),
        allowed=len(decisions) - rejected,
        rejected=rejected,
        rejection_rate=rejected / len(decisions),
        max_retry_after_s=max(decision.retry_after_s for decision in decisions),
    )


def _require_finite(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be an int or float")
    try:
        number = float(value)
    except OverflowError:
        raise ValueError(f"{name} is too large for a float") from None
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _require_positive(name: str, value: object) -> float:
    number = _require_finite(name, value)
    if number <= 0:
        raise ValueError(f"{name} must be positive")
    return number


def _require_capacity(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int")
    if not 1 <= value <= MAX_CAPACITY:
        raise ValueError(f"{name} must be between 1 and {MAX_CAPACITY}")
    return value


def _require_timestamp(name: str, value: object, last: float | None) -> float:
    number = _require_finite(name, value)
    if last is not None and number < last:
        raise ValueError(f"{name} must not precede the previous timestamp")
    return number


def _ceil_float(value: Fraction) -> float:
    """Return the smallest float not below the non-negative or finite ``value``."""
    try:
        number = float(value)
    except OverflowError:
        return math.inf if value > 0 else -math.inf
    if Fraction(number) < value:
        return math.nextafter(number, math.inf)
    return number


def _retry_after(now: float, ready: Fraction) -> float:
    # Rounding the target first keeps ``now + delay`` from landing early.
    target = _ceil_float(ready)
    if math.isinf(target):
        return math.inf
    return _ceil_float(Fraction(target) - Fraction(now))
