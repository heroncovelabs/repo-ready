"""Simulate token-bucket and sliding-window-counter rate limits for API quotas.

Both limiters are driven only by the timestamps (in seconds) that the caller
passes in; no clock is read.  Every request costs one unit of quota.  Denied
requests consume nothing.  Timestamps must be non-decreasing per limiter; equal
timestamps model a burst.

Algorithms
----------
:class:`TokenBucket` starts full, refills continuously at ``refill_rate``
tokens per second up to ``capacity``, and allows a request when at least one
token is available.

:class:`SlidingWindowCounter` uses fixed windows ``[k * window_s,
(k + 1) * window_s)`` aligned to timestamp zero.  With ``f`` the elapsed
fraction of the current window, it estimates the load as
``previous * (1 - f) + current`` and allows a request when that estimate plus
one does not exceed ``limit``.  This is the usual approximation of a sliding
log, not an exact log.

Precision
---------
Each number is read as its shortest decimal representation (``0.1`` means
exactly one tenth) and the arithmetic uses :class:`fractions.Fraction`, so
refills do not drift.  ``retry_after_s`` is the shortest wait, rounded up to a
float where needed, after which a retry at ``timestamp + retry_after_s`` is
allowed if no other request intervenes.  It is ``0.0`` for allowed requests
and ``math.inf`` when no finite float wait exists (for example a bucket
``capacity`` below one).

Errors and limits
-----------------
Wrong types (including ``bool``) raise ``TypeError``.  Non-finite, too large,
non-positive or out-of-order values raise ``ValueError``.  Negative timestamps
are valid.  A trace must be a non-empty ``Sequence``; one-shot iterators are not
accepted.  :class:`Decision` and :class:`SimulationResult` are output records
and are not validated.  Limiters are not thread-safe.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

__all__ = [
    "Decision",
    "SimulationResult",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate",
]


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``remaining`` is the quota left after the decision: fractional tokens for a
    token bucket, whole admissible requests for a sliding window.
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions and aggregate rejection statistics for a trace."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


def _finite(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be an int or float, got {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError:
        raise ValueError(f"{name} is too large") from None
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _positive(name: str, value: object) -> Fraction:
    number = _finite(name, value)
    if number <= 0:
        raise ValueError(f"{name} must be positive")
    return _exact(number)


def _exact(number: float) -> Fraction:
    return Fraction(float.__repr__(number))


def _retry_after(now: float, ready_at: Fraction) -> float:
    """Return a float wait such that ``now + wait`` reaches ``ready_at``."""
    try:
        wait = float(ready_at - _exact(now))
    except OverflowError:
        return math.inf
    while math.isfinite(now + wait) and _exact(now + wait) < ready_at:
        wait += max(math.ulp(wait), math.ulp(now + wait))
    return wait


class _Limiter:
    _last: float | None = None

    def request(self, timestamp: float) -> Decision:
        """Decide one request at ``timestamp`` and update the limiter.

        Raises ``TypeError`` if ``timestamp`` is not an int or float, and
        ``ValueError`` if it is not finite or precedes the previous request.
        A rejected call leaves the limiter unchanged.
        """
        now = self._check_order("timestamp", timestamp, self._last)
        decision = self._decide(now)
        self._last = now
        return decision

    @staticmethod
    def _check_order(name: str, value: object, previous: float | None) -> float:
        now = _finite(name, value)
        if previous is not None and now < previous:
            raise ValueError(f"{name} {now!r} precedes {previous!r}; timestamps must be monotonic")
        return now

    def _decide(self, now: float) -> Decision:
        raise NotImplementedError


class TokenBucket(_Limiter):
    """Token bucket that starts full."""

    def __init__(self, capacity: float, refill_rate: float) -> None:
        """Create a bucket.

        ``capacity`` (tokens) and ``refill_rate`` (tokens per second) must be
        positive finite ints or floats; otherwise ``TypeError`` or
        ``ValueError`` is raised.
        """
        self._capacity = _positive("capacity", capacity)
        self._rate = _positive("refill_rate", refill_rate)
        self._tokens = self._capacity

    def _decide(self, now: float) -> Decision:
        if self._last is not None:
            elapsed = _exact(now) - _exact(self._last)
            self._tokens = min(self._capacity, self._tokens + elapsed * self._rate)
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
    """Sliding-window-counter limiter over windows aligned to timestamp zero."""

    def __init__(self, limit: int, window_s: float) -> None:
        """Create a limiter.

        ``limit`` must be a positive int and ``window_s`` a positive finite int
        or float; otherwise ``TypeError`` or ``ValueError`` is raised.
        """
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise TypeError(f"limit must be an int, got {type(limit).__name__}")
        _positive("limit", limit)
        self._limit = limit
        self._window = _positive("window_s", window_s)
        self._index = 0
        self._previous = 0
        self._current = 0

    def _decide(self, now: float) -> Decision:
        position = _exact(now) / self._window
        index = math.floor(position)
        if index != self._index:
            self._previous = self._current if index == self._index + 1 else 0
            self._current = 0
            self._index = index
        load = self._previous * (1 - (position - index)) + self._current
        allowed = load + 1 <= self._limit
        retry = 0.0
        if allowed:
            self._current += 1
            load += 1
        else:
            retry = _retry_after(now, self._ready_at())
        return Decision(now, allowed, retry, float(math.floor(self._limit - load)))

    def _ready_at(self) -> Fraction:
        spare = self._limit - 1 - self._current
        if spare >= 0:
            # The previous window's weight decays enough within this window.
            windows = self._index + 1 - Fraction(spare, self._previous)
        else:
            # This window is full: its own weight must decay in the next one.
            windows = self._index + 1 + Fraction(1, self._limit)
        return windows * self._window


def simulate(
    limiter: TokenBucket | SlidingWindowCounter, trace: Sequence[float]
) -> SimulationResult:
    """Run every timestamp in ``trace`` through ``limiter``.

    The limiter keeps its state afterwards; statistics cover only this trace.
    The whole trace is validated before any request is made, so an invalid
    trace leaves the limiter unchanged.

    Raises ``TypeError`` for an unsupported limiter, a trace that is not a
    sequence (``str`` and ``bytes`` included) or a non-numeric timestamp, and
    ``ValueError`` for an empty trace or a non-finite or non-monotonic
    timestamp, including one earlier than the limiter's last request.
    """
    if not isinstance(limiter, (TokenBucket, SlidingWindowCounter)):
        raise TypeError(
            f"limiter must be a TokenBucket or SlidingWindowCounter, got {type(limiter).__name__}"
        )
    if isinstance(trace, (str, bytes, bytearray)) or not isinstance(trace, Sequence):
        raise TypeError(f"trace must be a sequence of timestamps, got {type(trace).__name__}")
    if not trace:
        raise ValueError("trace must not be empty")

    previous = limiter._last
    timestamps = []
    for position, value in enumerate(trace):
        previous = limiter._check_order(f"trace[{position}]", value, previous)
        timestamps.append(previous)

    decisions = tuple(limiter.request(timestamp) for timestamp in timestamps)
    total = len(decisions)
    rejected = sum(not decision.allowed for decision in decisions)
    return SimulationResult(
        decisions=decisions,
        total=total,
        allowed=total - rejected,
        rejected=rejected,
        rejection_rate=rejected / total,
        max_retry_after_s=max(decision.retry_after_s for decision in decisions),
    )
