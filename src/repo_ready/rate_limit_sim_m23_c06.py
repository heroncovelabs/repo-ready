"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, :class:`TokenBucket` and
:class:`SlidingWindowCounter`.  Both are driven only by the timestamps (in
seconds) that the caller passes in; no clock is read.  :func:`simulate` replays
a request trace through a limiter and aggregates the decisions::

    report = simulate(TokenBucket(capacity=2, refill_rate=1.0), [0.0, 0.0, 0.0])

Arithmetic is exact: each float is read as its shortest decimal representation
(``0.1`` means one tenth), so refills do not drift.  Reported ``remaining`` and
``retry_after_s`` values are floats.  A rejected request consumes nothing, and
sending it again at ``timestamp + retry_after_s`` (with no request in between)
is admitted.  ``retry_after_s`` is ``math.inf`` if that time is beyond the
float range.

Deliberate limits:

* every request costs exactly one unit (no weighted requests);
* capacities and limits are whole numbers from 1 to :data:`MAX_CAPACITY`;
* timestamps are any finite ``int`` or ``float`` (negative values included),
  converted to ``float``, and must be non-decreasing;
* a trace is a non-empty sequence (one-shot iterators are not accepted).

Invalid values raise ``ValueError``.  Wrong types raise
:class:`RateLimitTypeError`, which is both a ``TypeError`` and a
``ValueError``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

MAX_CAPACITY = 2**53


class RateLimitTypeError(TypeError, ValueError):
    """An argument has the wrong type."""


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``retry_after_s`` is ``0.0`` for admitted requests.  ``remaining`` is the
    quota left after this decision, possibly fractional.
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationReport:
    """Decisions for one trace, in trace order, with rejection statistics.

    ``rejection_rate`` is ``rejected / total``.  ``max_retry_after_s`` is
    ``0.0`` and ``first_rejected_at`` is ``None`` when nothing was rejected.
    ``max_consecutive_rejections`` is the longest run of rejected requests.
    """

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float
    first_rejected_at: float | None
    max_consecutive_rejections: int


class _Limiter:
    """Shared timestamp validation and ordering for the limiters."""

    def __init__(self) -> None:
        self._last: float | None = None

    def allow(self, timestamp: float) -> Decision:
        """Decide one request arriving at ``timestamp`` seconds.

        Raises :class:`RateLimitTypeError` if ``timestamp`` is not an ``int``
        or ``float``, and ``ValueError`` if it is not finite or is earlier than
        the previous request.  The limiter is unchanged when this raises.
        """
        now = _finite(timestamp, "timestamp")
        if self._last is not None and now < self._last:
            raise ValueError("timestamps must be non-decreasing")
        self._last = now
        return self._decide(now)

    def _decide(self, now: float) -> Decision:
        raise NotImplementedError


class TokenBucket(_Limiter):
    """Token bucket that starts full and refills continuously."""

    def __init__(self, capacity: int, refill_rate: float) -> None:
        """Create a bucket of ``capacity`` tokens.

        ``refill_rate`` is in tokens per second.  Raises
        :class:`RateLimitTypeError` for wrong types, and ``ValueError`` if
        ``capacity`` is outside ``1..MAX_CAPACITY`` or ``refill_rate`` is not
        finite and positive.
        """
        super().__init__()
        self._capacity = _count(capacity, "capacity")
        self._rate = _exact(_positive(refill_rate, "refill_rate"))
        self._tokens = Fraction(self._capacity)
        self._updated = Fraction(0)

    def _decide(self, now: float) -> Decision:
        exact_now = _exact(now)
        # A full bucket stays full, so the initial ``_updated`` never matters.
        if self._tokens < self._capacity:
            refill = (exact_now - self._updated) * self._rate
            self._tokens = min(Fraction(self._capacity), self._tokens + refill)
        self._updated = exact_now

        allowed = self._tokens >= 1
        retry_after = 0.0
        if allowed:
            self._tokens -= 1
        else:
            ready = exact_now + (1 - self._tokens) / self._rate
            retry_after = _retry_after(now, ready)
        return Decision(now, allowed, retry_after, float(self._tokens))


class SlidingWindowCounter(_Limiter):
    """Sliding-window counter over fixed windows aligned to timestamp zero.

    The usage estimate is the current window's count plus the previous
    window's count weighted by the fraction of it still inside the sliding
    window.  A request is admitted if the estimate plus one is at most
    ``limit``.
    """

    def __init__(self, limit: int, window_s: float) -> None:
        """Allow about ``limit`` requests per ``window_s`` seconds.

        Raises :class:`RateLimitTypeError` for wrong types, and ``ValueError``
        if ``limit`` is outside ``1..MAX_CAPACITY`` or ``window_s`` is not
        finite and positive.
        """
        super().__init__()
        self._limit = _count(limit, "limit")
        self._window = _exact(_positive(window_s, "window_s"))
        self._index = 0
        self._previous = 0
        self._current = 0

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
        retry_after = 0.0
        if allowed:
            self._current += 1
            estimate += 1
        else:
            retry_after = _retry_after(now, self._ready_at(start))
        return Decision(now, allowed, retry_after, float(self._limit - estimate))

    def _ready_at(self, start: Fraction) -> Fraction:
        """Earliest time a rejected request fits, given the window ``start``."""
        headroom = self._limit - 1
        if self._current <= headroom:
            # The previous window's weight only needs to decay far enough.
            share = Fraction(headroom - self._current, self._previous)
            return start + self._window * (1 - share)
        # The current window is too full: wait for it to decay as "previous".
        share = Fraction(headroom, self._current)
        return start + self._window * (2 - share)


def simulate(
    limiter: TokenBucket | SlidingWindowCounter, trace: Sequence[float]
) -> SimulationReport:
    """Replay the request timestamps in ``trace`` through ``limiter``.

    The limiter keeps its state, so a later call continues where this one
    ended.  The whole trace is validated before any request is applied.

    Raises :class:`RateLimitTypeError` if ``limiter`` is not one of the two
    limiters, ``trace`` is not a sequence, or a timestamp is not an ``int`` or
    ``float``.  Raises ``ValueError`` if ``trace`` is empty, a timestamp is not
    finite, or timestamps decrease (within the trace or relative to requests
    the limiter has already seen).
    """
    if not isinstance(limiter, (TokenBucket, SlidingWindowCounter)):
        raise RateLimitTypeError("limiter must be a TokenBucket or SlidingWindowCounter")
    if isinstance(trace, (str, bytes, bytearray, memoryview)) or not isinstance(
        trace, Sequence
    ):
        raise RateLimitTypeError("trace must be a sequence of timestamps")
    times = [_finite(value, "timestamp") for value in trace]
    if not times:
        raise ValueError("trace must not be empty")
    previous = limiter._last
    for now in times:
        if previous is not None and now < previous:
            raise ValueError("timestamps must be non-decreasing")
        previous = now

    decisions = tuple(limiter.allow(now) for now in times)
    rejections = [decision for decision in decisions if not decision.allowed]
    longest = streak = 0
    for decision in decisions:
        streak = 0 if decision.allowed else streak + 1
        longest = max(longest, streak)

    return SimulationReport(
        decisions=decisions,
        total=len(decisions),
        allowed=len(decisions) - len(rejections),
        rejected=len(rejections),
        rejection_rate=len(rejections) / len(decisions),
        max_retry_after_s=max((d.retry_after_s for d in rejections), default=0.0),
        first_rejected_at=rejections[0].timestamp if rejections else None,
        max_consecutive_rejections=longest,
    )


def _finite(value: object, name: str) -> float:
    """Return ``value`` as a finite float, or raise."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RateLimitTypeError(f"{name} must be an int or float")
    try:
        number = float(value)
    except OverflowError:
        raise ValueError(f"{name} must be finite") from None
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _positive(value: object, name: str) -> float:
    """Return ``value`` as a finite positive float, or raise."""
    number = _finite(value, name)
    if number <= 0:
        raise ValueError(f"{name} must be positive")
    return number


def _count(value: object, name: str) -> int:
    """Return ``value`` as an integer in ``1..MAX_CAPACITY``, or raise."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise RateLimitTypeError(f"{name} must be an integer")
    if not 1 <= value <= MAX_CAPACITY:
        raise ValueError(f"{name} must be between 1 and {MAX_CAPACITY}")
    return int(value)


def _exact(number: float) -> Fraction:
    """Exact value of the shortest decimal representation of ``number``."""
    return Fraction(repr(float(number)))


def _retry_after(now: float, ready: Fraction) -> float:
    """Float delay such that ``now + delay`` is not earlier than ``ready``."""
    try:
        target = float(ready)
    except OverflowError:
        return math.inf
    while math.isfinite(target) and _exact(target) < ready:
        target = math.nextafter(target, math.inf)
    delay = target - now
    while now + delay < target:
        delay = math.nextafter(delay, math.inf)
    return delay
