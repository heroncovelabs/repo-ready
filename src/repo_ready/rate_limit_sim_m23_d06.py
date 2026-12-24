"""Deterministic rate-limit simulators for API quotas.

:class:`TokenBucket` and :class:`SlidingWindowCounter` are driven only by
explicit timestamps in seconds; no clock is ever read.  :func:`simulate` runs a
request trace through a limiter and returns per-request decisions together with
aggregate rejection statistics.

Arithmetic is exact (:class:`fractions.Fraction`), so refills never drift.
Reported ``remaining`` values are rounded down.  A rejected request's
``retry_after_s`` is rounded up, so that a request at
``timestamp + retry_after_s`` is admitted if nothing else is admitted first.  It
is ``math.inf`` when that instant cannot be represented as a float.

Invalid values raise :class:`ValueError`.  Wrong types raise
:class:`InvalidTypeError`, which is both a :class:`TypeError` and a
:class:`ValueError`.

Deliberate limits:

* every request costs exactly one token;
* capacities and quotas are whole numbers from 1 to :data:`MAX_CAPACITY`;
* numbers must be ``int`` or ``float`` (not ``bool``) and finite as a float;
* timestamps may be negative or repeated, but must never decrease;
* sliding windows are aligned to timestamp zero, each covering
  ``[k * window_s, (k + 1) * window_s)``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

#: Largest capacity or quota; every whole number up to it is an exact float.
MAX_CAPACITY = 2**53


class InvalidTypeError(TypeError, ValueError):
    """An argument has the wrong type."""


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``remaining`` is the number of tokens (possibly fractional) left after the
    decision.  ``retry_after_s`` is ``0.0`` for an admitted request.
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
    """Decisions for a trace, in trace order, and aggregate rejection stats.

    ``rejection_rate`` is ``rejected / total``.  ``max_retry_after_s`` is ``0.0``
    and ``first_rejected_at`` is ``None`` when nothing was rejected.
    """

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float
    first_rejected_at: float | None


class TokenBucket:
    """Token bucket that starts full and refills continuously up to capacity."""

    def __init__(self, rate_per_s: float, capacity: int) -> None:
        """Create a bucket refilling ``rate_per_s`` tokens per second.

        Raises ``InvalidTypeError`` for wrong types and ``ValueError`` if
        ``rate_per_s`` is not positive and finite or ``capacity`` is not between
        1 and ``MAX_CAPACITY``.
        """
        self._rate = Fraction(_require_positive("rate_per_s", rate_per_s))
        self._capacity = _require_capacity("capacity", capacity)
        self._tokens = Fraction(self._capacity)
        self._last: float | None = None

    def allow(self, timestamp: float) -> Decision:
        """Decide one request arriving at ``timestamp`` seconds.

        Raises ``InvalidTypeError`` for a wrong type and ``ValueError`` if
        ``timestamp`` is not finite or precedes the previous request.  A call
        that raises leaves the bucket unchanged.
        """
        now = _require_timestamp("timestamp", timestamp, self._last)
        if self._last is not None:
            elapsed = Fraction(now) - Fraction(self._last)
            self._tokens = min(Fraction(self._capacity), self._tokens + elapsed * self._rate)
        self._last = now

        if self._tokens >= 1:
            self._tokens -= 1
            return Decision(now, True, 0.0, _round_down(self._tokens))
        ready = Fraction(now) + (1 - self._tokens) / self._rate
        return Decision(now, False, _retry_after(now, ready), _round_down(self._tokens))


class SlidingWindowCounter:
    """Sliding-window-counter limiter over two adjacent fixed windows.

    The load at a given instant is the current window's admitted count plus the
    previous window's count weighted by the fraction of it still covered by the
    sliding window.  A request is admitted if the load plus one does not exceed
    ``limit``.  Rejected requests are not counted.
    """

    def __init__(self, limit: int, window_s: float) -> None:
        """Create a limiter admitting about ``limit`` requests per ``window_s``.

        Raises ``InvalidTypeError`` for wrong types and ``ValueError`` if
        ``limit`` is not between 1 and ``MAX_CAPACITY`` or ``window_s`` is not
        positive and finite.
        """
        self._limit = _require_capacity("limit", limit)
        self._window = Fraction(_require_positive("window_s", window_s))
        self._index = 0
        self._current = 0
        self._previous = 0
        self._last: float | None = None

    def allow(self, timestamp: float) -> Decision:
        """Decide one request arriving at ``timestamp`` seconds.

        Raises ``InvalidTypeError`` for a wrong type and ``ValueError`` if
        ``timestamp`` is not finite or precedes the previous request.  A call
        that raises leaves the limiter unchanged.
        """
        now = _require_timestamp("timestamp", timestamp, self._last)
        index = math.floor(Fraction(now) / self._window)
        if index != self._index:
            self._previous = self._current if index == self._index + 1 else 0
            self._current = 0
            self._index = index
        self._last = now

        start = index * self._window
        weight = 1 - (Fraction(now) - start) / self._window
        free = self._limit - self._previous * weight - self._current
        if free >= 1:
            self._current += 1
            return Decision(now, True, 0.0, _round_down(free - 1))
        retry = _retry_after(now, self._ready_at(start))
        return Decision(now, False, retry, _round_down(max(free, Fraction(0))))

    def _ready_at(self, start: Fraction) -> Fraction:
        """Return the earliest instant at which a rejected request would fit."""
        slack = self._limit - 1 - self._current
        if slack >= 0:
            # Wait for enough of the previous window to slide out.
            return start + self._window * (1 - Fraction(slack, self._previous))
        # The current window alone is full: it must partly slide out of the next.
        return start + self._window + self._window / self._limit


def simulate(
    limiter: TokenBucket | SlidingWindowCounter,
    timestamps: Sequence[float],
) -> SimulationResult:
    """Run the request trace ``timestamps`` through ``limiter``, in order.

    The limiter keeps its state afterwards, so a later trace may not start
    before this one ends.  The whole trace is validated before any request is
    applied, so a call that raises leaves the limiter unchanged.

    Raises ``InvalidTypeError`` if ``limiter`` is not one of the two limiters,
    ``timestamps`` is not a sequence (strings and bytes are refused) or an entry
    is not a number.  Raises ``ValueError`` if the trace is empty, or an entry is
    not finite or precedes the one before it (or the limiter's last request).
    """
    if not isinstance(limiter, (TokenBucket, SlidingWindowCounter)):
        raise InvalidTypeError("limiter must be a TokenBucket or SlidingWindowCounter")
    if isinstance(timestamps, (str, bytes, bytearray)) or not isinstance(timestamps, Sequence):
        raise InvalidTypeError("timestamps must be a sequence of numbers")
    if not timestamps:
        raise ValueError("timestamps must not be empty")

    trace: list[float] = []
    last = limiter._last
    for position, value in enumerate(timestamps):
        last = _require_timestamp(f"timestamps[{position}]", value, last)
        trace.append(last)

    decisions = tuple(limiter.allow(now) for now in trace)
    rejections = [decision for decision in decisions if not decision.allowed]
    return SimulationResult(
        decisions=decisions,
        total=len(decisions),
        allowed=len(decisions) - len(rejections),
        rejected=len(rejections),
        rejection_rate=len(rejections) / len(decisions),
        max_retry_after_s=max((d.retry_after_s for d in rejections), default=0.0),
        first_rejected_at=rejections[0].timestamp if rejections else None,
    )


def _require_finite(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InvalidTypeError(f"{name} must be an int or float")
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
        raise InvalidTypeError(f"{name} must be an int")
    if not 1 <= value <= MAX_CAPACITY:
        raise ValueError(f"{name} must be between 1 and {MAX_CAPACITY}")
    return value


def _require_timestamp(name: str, value: object, last: float | None) -> float:
    number = _require_finite(name, value)
    if last is not None and number < last:
        raise ValueError(f"{name} must not precede the previous timestamp")
    return number


def _round_up(value: Fraction) -> float:
    """Return the smallest float not below ``value`` (possibly ``inf``)."""
    try:
        result = float(value)
    except OverflowError:
        return math.inf
    return math.nextafter(result, math.inf) if result < value else result


def _round_down(value: Fraction) -> float:
    """Return the largest float not above the in-range, non-negative ``value``."""
    result = float(value)
    return math.nextafter(result, -math.inf) if result > value else result


def _retry_after(now: float, ready: Fraction) -> float:
    # Round the target instant up first: then ``now + delay`` in float
    # arithmetic cannot round to a value before it.
    target = _round_up(ready)
    if math.isinf(target):
        return math.inf
    return _round_up(Fraction(target) - Fraction(now))
