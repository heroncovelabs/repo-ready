"""Deterministic token-bucket and sliding-window-counter rate-limit simulators.

Both limiters are driven only by caller-supplied timestamps in seconds; no
clock is read.  Feed requests one at a time with ``allow`` or replay a whole
trace with :func:`simulate`.  Timestamps may be any finite ``int`` or ``float``
(negative values included) and must never decrease; equal timestamps model a
burst.  A rejected request consumes no quota.

Arithmetic is exact (:class:`fractions.Fraction`), with a tolerance of 1e-9
requests (and 1e-9 of a window at window boundaries) so that binary float
representation error, such as ``0.3 - 0.2 < 0.1``, does not flip a decision.

Errors: every invalid value raises ``ValueError``.  Wrong types raise
:class:`RateLimitTypeError`, which subclasses both ``TypeError`` and
``ValueError``.  Booleans are not accepted as numbers.

Deliberate limits: every request costs exactly one unit; numbers must be
``int`` or ``float`` and fit in a finite float; sliding windows are aligned to
multiples of ``window_s`` counted from timestamp 0; empty traces are rejected.
Very large timestamps (such as Unix epochs) carry float spacing coarser than
the tolerance above.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Set
from dataclasses import dataclass
from fractions import Fraction

_TOLERANCE = Fraction(1, 10**9)


class RateLimitTypeError(TypeError, ValueError):
    """An argument has the wrong type."""


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``retry_after_s`` is ``0.0`` for an allowed request.  For a rejected one it
    is the wait until a request would be allowed, assuming no other requests in
    between, or ``math.inf`` if it can never be (or the wait exceeds the float
    range).  ``remaining`` is the unused quota after this request, never
    negative and possibly fractional.
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class RejectionStats:
    """Aggregate counts for a simulated trace.

    ``rejection_rate`` is ``rejected / total``.  ``max_retry_after_s`` is the
    largest ``retry_after_s`` in the trace (``0.0`` with no rejections).
    """

    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions, in trace order, and their aggregate stats."""

    decisions: tuple[Decision, ...]
    stats: RejectionStats


class TokenBucket:
    """Token bucket that starts full and refills continuously.

    A request is allowed when at least one token is available.  A ``capacity``
    below 1 is valid but can never admit a request.
    """

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        """Create a bucket refilling ``rate_per_s`` tokens up to ``capacity``.

        Raises ``ValueError`` unless both are positive finite numbers
        (:class:`RateLimitTypeError` for non-numbers).
        """
        self._rate = Fraction(_require_positive("rate_per_s", rate_per_s))
        self._capacity = Fraction(_require_positive("capacity", capacity))
        self._tokens = self._capacity
        self._last: float | None = None

    def allow(self, timestamp: float) -> Decision:
        """Decide one request made at ``timestamp`` seconds.

        Raises ``ValueError`` if ``timestamp`` is not finite or precedes the
        previous request (:class:`RateLimitTypeError` for non-numbers).  The
        limiter is unchanged when an error is raised.
        """
        now = _require_timestamp("timestamp", timestamp, self._last)
        if self._last is not None:
            elapsed = Fraction(now) - Fraction(self._last)
            self._tokens = min(self._capacity, self._tokens + elapsed * self._rate)
        self._last = now

        allowed = self._tokens >= 1 - _TOLERANCE
        retry_after = 0.0
        if allowed:
            self._tokens -= 1
        elif self._capacity < 1 - _TOLERANCE:
            retry_after = math.inf
        else:
            wait = (1 - self._tokens) / self._rate
            retry_after = _wait_until(now, Fraction(now) + wait)
        return Decision(now, allowed, retry_after, float(max(self._tokens, 0)))


class SlidingWindowCounter:
    """Sliding-window counter approximating ``limit`` requests per window.

    The load is ``previous * (1 - f) + current``, where ``previous`` and
    ``current`` count allowed requests in the last and present fixed windows
    and ``f`` is the elapsed fraction of the present window.  A request is
    allowed when the load plus one does not exceed ``limit``.
    """

    def __init__(self, limit: int, window_s: float) -> None:
        """Create a limiter of ``limit`` requests per ``window_s`` seconds.

        Raises ``ValueError`` unless ``limit`` is a positive ``int`` and
        ``window_s`` a positive finite number (:class:`RateLimitTypeError` for
        wrong types, including a ``float`` limit).
        """
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise RateLimitTypeError("limit must be an int")
        _require_positive("limit", limit)
        self._limit = limit
        self._window = Fraction(_require_positive("window_s", window_s))
        self._index = 0
        self._previous = 0
        self._current = 0
        self._last: float | None = None

    def allow(self, timestamp: float) -> Decision:
        """Decide one request made at ``timestamp`` seconds.

        Raises ``ValueError`` if ``timestamp`` is not finite or precedes the
        previous request (:class:`RateLimitTypeError` for non-numbers).  The
        limiter is unchanged when an error is raised.
        """
        now = _require_timestamp("timestamp", timestamp, self._last)
        position = Fraction(now) / self._window
        index = math.floor(position + _TOLERANCE)
        if self._last is None or index > self._index:
            adjacent = self._last is not None and index == self._index + 1
            self._previous = self._current if adjacent else 0
            self._current = 0
            self._index = index
        self._last = now

        elapsed = max(position - index, Fraction(0))
        load = self._previous * (1 - elapsed) + self._current
        allowed = load + 1 <= self._limit + _TOLERANCE
        retry_after = 0.0
        if allowed:
            self._current += 1
            load += 1
        else:
            retry_after = _wait_until(now, self._next_admission())
        return Decision(now, allowed, retry_after, float(max(self._limit - load, 0)))

    def _next_admission(self) -> Fraction:
        """Return the earliest time a currently rejected request would pass."""
        spare = self._limit - 1 - self._current
        if spare >= 0:
            # The previous window's weight decays enough within this window.
            position = self._index + 1 - Fraction(spare, self._previous)
        else:
            # This window is full: wait for its weight to decay in the next one.
            position = self._index + 2 - Fraction(self._limit - 1, self._current)
        return position * self._window


def simulate(
    limiter: TokenBucket | SlidingWindowCounter,
    timestamps: Iterable[float],
) -> SimulationResult:
    """Replay a request trace through ``limiter``, one request per timestamp.

    The limiter's existing state is used and updated.  The whole trace is
    validated first, so an invalid trace leaves the limiter unchanged.

    Raises ``ValueError`` if the trace is empty, holds a non-finite value,
    decreases, or starts before the limiter's last request.  Raises
    :class:`RateLimitTypeError` if ``limiter`` is not one of the two limiters,
    ``timestamps`` is not an ordered iterable (strings, bytes, mappings and
    sets are refused) or an element is not a number.
    """
    if not isinstance(limiter, (TokenBucket, SlidingWindowCounter)):
        raise RateLimitTypeError("limiter must be a TokenBucket or SlidingWindowCounter")
    if isinstance(timestamps, (str, bytes, bytearray, Mapping, Set)) or not isinstance(
        timestamps, Iterable
    ):
        raise RateLimitTypeError("timestamps must be an ordered iterable of numbers")

    trace: list[float] = []
    last = limiter._last
    for position, value in enumerate(timestamps):
        last = _require_timestamp(f"timestamps[{position}]", value, last)
        trace.append(last)
    if not trace:
        raise ValueError("timestamps must not be empty")

    decisions = tuple(limiter.allow(value) for value in trace)
    rejected = sum(not decision.allowed for decision in decisions)
    stats = RejectionStats(
        total=len(decisions),
        allowed=len(decisions) - rejected,
        rejected=rejected,
        rejection_rate=rejected / len(decisions),
        max_retry_after_s=max(decision.retry_after_s for decision in decisions),
    )
    return SimulationResult(decisions, stats)


def _require_finite(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RateLimitTypeError(f"{name} must be an int or float")
    try:
        number = float(value)
    except OverflowError:
        raise ValueError(f"{name} is too large") from None
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _require_positive(name: str, value: object) -> float:
    number = _require_finite(name, value)
    if number <= 0:
        raise ValueError(f"{name} must be positive")
    return number


def _require_timestamp(name: str, value: object, last: float | None) -> float:
    number = _require_finite(name, value)
    if last is not None and number < last:
        raise ValueError(f"{name} must not precede the previous timestamp")
    return number


def _wait_until(now: float, target: Fraction) -> float:
    """Return the delay from ``now`` to the first float not before ``target``."""
    try:
        moment = float(target)
    except OverflowError:
        return math.inf
    if moment < target:
        moment = math.nextafter(moment, math.inf)
    return moment - now
