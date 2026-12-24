"""Deterministic token-bucket and sliding-window-counter rate-limit simulators.

Both limiters are driven only by timestamps (in seconds) supplied by the
caller; the wall clock is never read.  :func:`simulate` replays a trace of
request timestamps and reports each decision plus aggregate rejection stats.

Models
------
:class:`TokenBucket` starts full, refills continuously at ``refill_rate``
tokens per second up to ``capacity``, and spends one token per allowed request.

:class:`SlidingWindowCounter` counts allowed requests in fixed windows aligned
to multiples of ``window_s`` from time zero.  With ``f`` the elapsed fraction
of the current window, the load is ``previous * (1 - f) + current``; a request
is allowed when the load plus one does not exceed ``limit``.

Denied requests consume nothing.  ``retry_after_s`` is ``0.0`` for allowed
requests.  For denied ones it is the wait after which a retry succeeds if no
other request is admitted first, rounded up as needed so that
``timestamp + retry_after_s`` is admitted.  It is ``inf`` when the wait is too
large for a float.

Arithmetic is exact (:class:`fractions.Fraction`).  A float is read as its
shortest decimal representation, so ``0.1`` means one tenth.

Deliberate limits
-----------------
* Every request costs exactly one token; weighted requests are not modelled.
* ``capacity`` and ``limit`` are integers from 1 to ``MAX_CAPACITY`` (2**53),
  the range in which every count is exact as a float.
* Rates, window lengths and timestamps are ``int`` or ``float`` (not ``bool``)
  and must be finite as floats.  Rates and window lengths must be positive.
  Timestamps may be zero or negative, and must never decrease; equal
  timestamps form a burst.
* Empty traces are rejected.
* :class:`Decision`, :class:`RateLimitStats` and :class:`SimulationResult` are
  output records built by this module; they do not validate their fields.

Wrong types raise ``TypeError``; bad values raise ``ValueError``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Set
from dataclasses import dataclass
from fractions import Fraction

__all__ = [
    "MAX_CAPACITY",
    "Decision",
    "RateLimitStats",
    "SimulationResult",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate",
]

MAX_CAPACITY = 2**53


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``remaining`` is the (possibly fractional) number of tokens left after the
    decision; for the sliding window it is ``limit`` minus the current load,
    never below zero.
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class RateLimitStats:
    """Aggregate results of a simulated trace."""

    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions, in trace order, and their aggregate stats."""

    decisions: tuple[Decision, ...]
    stats: RateLimitStats


def _exact(name: str, value: object) -> Fraction:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be an int or float, got {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError:
        raise ValueError(f"{name} is too large for a float") from None
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    if isinstance(value, int):
        return Fraction(int(value))
    return Fraction(float.__repr__(value))


def _positive(name: str, value: object) -> Fraction:
    number = _exact(name, value)
    if number <= 0:
        raise ValueError(f"{name} must be positive")
    return number


def _count(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if not 1 <= value <= MAX_CAPACITY:
        raise ValueError(f"{name} must be between 1 and {MAX_CAPACITY}")
    return int(value)


def _retry_after(now: Fraction, target: Fraction) -> float:
    """Return a float wait that reaches ``target`` when added to ``now``."""
    try:
        wait = float(target - now)
    except OverflowError:
        return math.inf
    start = float(now)
    while True:
        end = start + wait
        if not math.isfinite(end) or Fraction(repr(end)) >= target:
            return wait
        wait += max(math.ulp(wait), math.ulp(end))


class TokenBucket:
    """Token-bucket limiter that starts with a full bucket."""

    def __init__(self, capacity: int, refill_rate: float) -> None:
        """Create a bucket of ``capacity`` tokens refilled per second.

        Raises ``TypeError`` for wrong types and ``ValueError`` for a capacity
        outside ``1..MAX_CAPACITY`` or a rate that is not positive and finite.
        """
        self._capacity = _count("capacity", capacity)
        self._rate = _positive("refill_rate", refill_rate)
        self._tokens = Fraction(self._capacity)
        self._last: Fraction | None = None

    def _fresh(self) -> TokenBucket:
        clone = TokenBucket(self._capacity, 1)
        clone._rate = self._rate
        return clone

    def allow(self, timestamp: float) -> Decision:
        """Decide one request at ``timestamp``.

        Raises ``TypeError`` for a non-numeric timestamp and ``ValueError`` for
        a non-finite one or one earlier than the previous request.  State is
        unchanged when an error is raised.
        """
        now = _exact("timestamp", timestamp)
        if self._last is not None:
            if now < self._last:
                raise ValueError("timestamps must not decrease")
            self._tokens = min(
                Fraction(self._capacity),
                self._tokens + (now - self._last) * self._rate,
            )
        self._last = now
        allowed = self._tokens >= 1
        retry = 0.0
        if allowed:
            self._tokens -= 1
        else:
            retry = _retry_after(now, now + (1 - self._tokens) / self._rate)
        return Decision(float(now), allowed, retry, float(self._tokens))


class SlidingWindowCounter:
    """Sliding-window-counter limiter over two adjacent fixed windows."""

    def __init__(self, limit: int, window_s: float) -> None:
        """Allow about ``limit`` requests per ``window_s`` seconds.

        Raises ``TypeError`` for wrong types and ``ValueError`` for a limit
        outside ``1..MAX_CAPACITY`` or a window that is not positive and finite.
        """
        self._limit = _count("limit", limit)
        self._window = _positive("window_s", window_s)
        self._last: Fraction | None = None
        self._index = 0
        self._previous = 0
        self._current = 0

    def _fresh(self) -> SlidingWindowCounter:
        clone = SlidingWindowCounter(self._limit, 1)
        clone._window = self._window
        return clone

    def allow(self, timestamp: float) -> Decision:
        """Decide one request at ``timestamp``.

        Raises ``TypeError`` for a non-numeric timestamp and ``ValueError`` for
        a non-finite one or one earlier than the previous request.  State is
        unchanged when an error is raised.
        """
        now = _exact("timestamp", timestamp)
        if self._last is not None and now < self._last:
            raise ValueError("timestamps must not decrease")
        index = math.floor(now / self._window)
        if self._last is None:
            self._index = index
        elif index != self._index:
            self._previous = self._current if index == self._index + 1 else 0
            self._current = 0
            self._index = index
        self._last = now
        elapsed = now / self._window - index
        load = self._previous * (1 - elapsed) + self._current
        allowed = load + 1 <= self._limit
        retry = 0.0
        if allowed:
            self._current += 1
            load += 1
        else:
            retry = _retry_after(now, self._next_admission())
        remaining = max(Fraction(0), self._limit - load)
        return Decision(float(now), allowed, retry, float(remaining))

    def _next_admission(self) -> Fraction:
        """Return the earliest time a denied request could be admitted."""
        spare = self._limit - 1 - self._current
        if spare >= 0:
            position = self._index + 1 - Fraction(spare, self._previous)
        else:
            # The current window is full: wait for it to decay in the next one.
            position = self._index + 2 - Fraction(self._limit - 1, self._current)
        return position * self._window


def simulate(
    limiter: TokenBucket | SlidingWindowCounter, timestamps: Iterable[float]
) -> SimulationResult:
    """Replay ``timestamps`` against a fresh copy of ``limiter``.

    Only the configuration of ``limiter`` is used; its state is neither read nor
    changed.  The whole trace is validated before any request is decided.

    Raises ``TypeError`` if ``limiter`` is not a supported limiter, if
    ``timestamps`` is not an ordered iterable (text, bytes, sets and mappings
    are refused) or holds a non-numeric item, and ``ValueError`` if the trace
    is empty, holds a non-finite item or decreases.
    """
    if not isinstance(limiter, (TokenBucket, SlidingWindowCounter)):
        raise TypeError(
            "limiter must be a TokenBucket or SlidingWindowCounter, "
            f"got {type(limiter).__name__}"
        )
    unordered = (str, bytes, bytearray, memoryview, Set, Mapping)
    if isinstance(timestamps, unordered) or not isinstance(timestamps, Iterable):
        raise TypeError(
            "timestamps must be an ordered iterable of numbers, "
            f"got {type(timestamps).__name__}"
        )
    trace = list(timestamps)
    if not trace:
        raise ValueError("timestamps must not be empty")
    exact = [_exact(f"timestamps[{i}]", value) for i, value in enumerate(trace)]
    for i in range(1, len(exact)):
        if exact[i] < exact[i - 1]:
            raise ValueError(f"timestamps[{i}] is earlier than timestamps[{i - 1}]")
    runner = limiter._fresh()
    decisions = tuple(runner.allow(value) for value in trace)
    rejected = sum(not decision.allowed for decision in decisions)
    stats = RateLimitStats(
        total=len(decisions),
        allowed=len(decisions) - rejected,
        rejected=rejected,
        rejection_rate=rejected / len(decisions),
        max_retry_after_s=max(decision.retry_after_s for decision in decisions),
    )
    return SimulationResult(decisions, stats)
