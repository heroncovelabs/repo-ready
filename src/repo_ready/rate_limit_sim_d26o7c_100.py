"""Deterministic token-bucket and sliding-window-counter simulators for API quotas.

Time is always supplied by the caller as a timestamp in seconds; no clock is
read.  Each request costs exactly one token.

Algorithms
----------
:class:`TokenBucket` starts full, refills continuously at ``refill_rate``
tokens per second up to ``capacity`` and admits a request when at least one
whole token is available.

:class:`SlidingWindowCounter` counts admitted requests in fixed windows of
``window_s`` seconds aligned to timestamp ``0``.  The load at time ``t`` is
estimated as ``previous * (1 - elapsed / window_s) + current`` and a request
is admitted when ``estimate + 1 <= limit``.  This is the usual approximation
of a sliding window, not an exact request log.

Arithmetic
----------
State is kept in exact rational arithmetic on the binary values of the given
floats, so no error accumulates.  Note that a float such as ``0.1`` is not
exactly one tenth.  ``retry_after_s`` is rounded up, so that (absent other
requests) a retry at ``timestamp + retry_after_s`` is admitted.  It is
``math.inf`` when that wait or retry time exceeds the largest finite float.
``remaining`` is rounded down.

Deliberate limits
-----------------
* Capacities and limits are integers from ``1`` to ``MAX_CAPACITY`` (``2**53``).
* Rates, window lengths and timestamps are finite ``int`` or ``float`` values
  (not ``bool``); an ``int`` must be exactly representable as a ``float``.
  Timestamps may be negative.
* Timestamps must be non-decreasing; equal timestamps model a burst.

Invalid rates, capacities, window lengths and timestamps (including values of
the wrong type) raise :class:`ValueError`.  Passing the wrong kind of object as
a limiter or decision collection raises :class:`TypeError`.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

__all__ = [
    "MAX_CAPACITY",
    "Decision",
    "SimulationResult",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate",
]

MAX_CAPACITY = 2**53
_MAX_FLOAT = sys.float_info.max


def _finite(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be an int or float, got {type(value).__name__}")
    # The range comparison is False for NaN and safe for arbitrarily large ints.
    if not -_MAX_FLOAT <= value <= _MAX_FLOAT:
        raise ValueError(f"{name} must be finite and within float range")
    number = float(value)
    if number != value:
        raise ValueError(f"{name} is not exactly representable as a float")
    return number


def _positive(name: str, value: object) -> float:
    number = _finite(name, value)
    if number <= 0:
        raise ValueError(f"{name} must be positive")
    return number


def _capacity(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int, got {type(value).__name__}")
    if not 1 <= value <= MAX_CAPACITY:
        raise ValueError(f"{name} must be between 1 and {MAX_CAPACITY}")
    return int(value)


def _round_up(value: Fraction) -> float:
    """Return the smallest float not below the non-huge-negative ``value``."""
    if value > _MAX_FLOAT:
        return math.inf
    number = float(value)
    return math.nextafter(number, math.inf) if Fraction(number) < value else number


def _round_down(value: Fraction) -> float:
    number = float(value)
    return math.nextafter(number, -math.inf) if Fraction(number) > value else number


def _retry_after(now: float, ready: Fraction) -> float:
    target = _round_up(ready)
    if math.isinf(target):
        return math.inf
    # now + wait >= target exactly, so float addition cannot round below target.
    return _round_up(Fraction(target) - Fraction(now))


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``retry_after_s`` is ``0.0`` for admitted requests and positive (possibly
    ``math.inf``) for denied ones.  ``remaining`` is the quota left after the
    decision.  Raises ``ValueError`` for values that break these rules.
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float

    def __post_init__(self) -> None:
        _finite("timestamp", self.timestamp)
        if not isinstance(self.allowed, bool):
            raise ValueError("allowed must be a bool")
        if self.retry_after_s != math.inf:
            _finite("retry_after_s", self.retry_after_s)
        if self.allowed != (self.retry_after_s == 0) or self.retry_after_s < 0:
            raise ValueError("retry_after_s must be 0 if allowed, else positive")
        if _finite("remaining", self.remaining) < 0:
            raise ValueError("remaining must not be negative")


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions of a trace and their aggregate rejection stats.

    ``decisions`` must be a non-empty tuple of :class:`Decision`.  Raises
    ``TypeError`` for other types and ``ValueError`` when it is empty.
    """

    decisions: tuple[Decision, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.decisions, tuple) or not all(
            isinstance(item, Decision) for item in self.decisions
        ):
            raise TypeError("decisions must be a tuple of Decision")
        if not self.decisions:
            raise ValueError("decisions must not be empty")

    @property
    def total(self) -> int:
        """Number of requests."""
        return len(self.decisions)

    @property
    def allowed(self) -> int:
        """Number of admitted requests."""
        return sum(item.allowed for item in self.decisions)

    @property
    def rejected(self) -> int:
        """Number of denied requests."""
        return self.total - self.allowed

    @property
    def rejection_rate(self) -> float:
        """Denied requests divided by all requests."""
        return self.rejected / self.total

    @property
    def max_retry_after_s(self) -> float:
        """Longest ``retry_after_s``; ``0.0`` when nothing was denied."""
        return max(item.retry_after_s for item in self.decisions)


class TokenBucket:
    """Token bucket holding up to ``capacity`` tokens, initially full."""

    def __init__(self, capacity: int, refill_rate: float) -> None:
        """Create a bucket.

        Raises ``ValueError`` unless ``capacity`` is an int in
        ``[1, MAX_CAPACITY]`` and ``refill_rate`` (tokens per second) is a
        positive finite number.
        """
        self._capacity = _capacity("capacity", capacity)
        self._rate = Fraction(_positive("refill_rate", refill_rate))
        self._tokens = Fraction(self._capacity)
        self._last: float | None = None

    @property
    def last_timestamp(self) -> float | None:
        """Latest timestamp processed, or ``None`` before the first request."""
        return self._last

    def allow(self, timestamp: float) -> Decision:
        """Decide one request at ``timestamp``.

        Raises ``ValueError``, leaving the state unchanged, if ``timestamp``
        is not a finite number or precedes :attr:`last_timestamp`.
        """
        now = _finite("timestamp", timestamp)
        if self._last is not None:
            if now < self._last:
                raise ValueError("timestamps must be non-decreasing")
            elapsed = Fraction(now) - Fraction(self._last)
            self._tokens = min(
                Fraction(self._capacity), self._tokens + elapsed * self._rate
            )
        self._last = now
        allowed = self._tokens >= 1
        retry = 0.0
        if allowed:
            self._tokens -= 1
        else:
            retry = _retry_after(now, Fraction(now) + (1 - self._tokens) / self._rate)
        return Decision(now, allowed, retry, _round_down(self._tokens))


class SlidingWindowCounter:
    """Sliding-window counter admitting about ``limit`` requests per window."""

    def __init__(self, limit: int, window_s: float) -> None:
        """Create a counter.

        Raises ``ValueError`` unless ``limit`` is an int in
        ``[1, MAX_CAPACITY]`` and ``window_s`` is a positive finite number.
        """
        self._limit = _capacity("limit", limit)
        self._window = Fraction(_positive("window_s", window_s))
        self._index = 0
        self._current = 0
        self._previous = 0
        self._last: float | None = None

    @property
    def last_timestamp(self) -> float | None:
        """Latest timestamp processed, or ``None`` before the first request."""
        return self._last

    def allow(self, timestamp: float) -> Decision:
        """Decide one request at ``timestamp``.

        ``remaining`` is ``limit`` minus the estimated load, never below zero.
        Raises ``ValueError``, leaving the state unchanged, if ``timestamp``
        is not a finite number or precedes :attr:`last_timestamp`.
        """
        now = _finite("timestamp", timestamp)
        if self._last is not None and now < self._last:
            raise ValueError("timestamps must be non-decreasing")
        index = math.floor(Fraction(now) / self._window)
        if index != self._index:
            self._previous = self._current if index == self._index + 1 else 0
            self._current = 0
            self._index = index
        self._last = now
        start = index * self._window
        weight = 1 - (Fraction(now) - start) / self._window
        estimate = self._previous * weight + self._current
        allowed = estimate + 1 <= self._limit
        retry = 0.0
        if allowed:
            self._current += 1
            estimate += 1
        else:
            retry = _retry_after(now, self._ready_at(start))
        remaining = max(Fraction(0), self._limit - estimate)
        return Decision(now, allowed, retry, _round_down(remaining))

    def _ready_at(self, start: Fraction) -> Fraction:
        """Return the earliest time a denied request would be admitted."""
        spare = self._limit - 1 - self._current
        if spare >= 0:
            # A denial with spare room implies the previous window is non-empty.
            return start + self._window * (1 - Fraction(spare, self._previous))
        # The current window is full: wait for its weight to decay in the next.
        return start + self._window + self._window / self._current


def simulate(
    limiter: TokenBucket | SlidingWindowCounter, timestamps: Sequence[float]
) -> SimulationResult:
    """Run a request trace through ``limiter`` and collect the decisions.

    The limiter keeps its state, so a later trace continues from this one.
    The whole trace is validated before any request is processed.

    Raises ``TypeError`` if ``limiter`` is not one of the two limiter classes.
    Raises ``ValueError`` if ``timestamps`` is not a non-empty sequence (text
    and bytes are refused) of finite, non-decreasing numbers that do not
    precede ``limiter.last_timestamp``.
    """
    if not isinstance(limiter, (TokenBucket, SlidingWindowCounter)):
        raise TypeError("limiter must be a TokenBucket or SlidingWindowCounter")
    if isinstance(timestamps, (str, bytes, bytearray)) or not isinstance(
        timestamps, Sequence
    ):
        raise ValueError("timestamps must be a sequence of numbers")
    if not timestamps:
        raise ValueError("timestamps must not be empty")
    trace: list[float] = []
    previous = limiter.last_timestamp
    for position, value in enumerate(timestamps):
        now = _finite(f"timestamps[{position}]", value)
        if previous is not None and now < previous:
            raise ValueError(f"timestamps[{position}] decreases; trace must be monotonic")
        trace.append(now)
        previous = now
    return SimulationResult(tuple(limiter.allow(now) for now in trace))
