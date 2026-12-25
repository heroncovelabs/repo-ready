"""Deterministic token-bucket and sliding-window-counter rate-limit simulators.

Time is supplied by the caller as explicit timestamps in seconds; no clock is
ever read.  Timestamps must be non-decreasing (equal values form a burst).

Arithmetic is exact.  A float is read as the shortest decimal that represents
it (``0.1`` means one tenth), so refills do not drift.  ``retry_after_s`` is
rounded up to a float whose decimal value is not earlier than the exact wait.
Add it to the timestamp in exact or decimal arithmetic if the boundary matters,
because float addition itself may round down.

Models
------
Token bucket: the bucket starts full, gains ``rate_per_s`` tokens per second up
to ``capacity``, and each admitted request takes one token.

Sliding window counter: fixed windows of ``window_s`` seconds are aligned to
timestamp ``0``.  The usage estimate is
``previous * (1 - elapsed / window_s) + current``, and a request is admitted
when ``estimate + 1 <= limit``.

Deliberate limits
-----------------
* Every request costs exactly one unit; weighted requests are not modelled.
* Numbers are ``int`` or ``float`` (not ``bool``) and must fit in a finite
  float.  Rates, capacities, limits and windows must be greater than zero.
* A capacity or limit below one is valid but never admits a request, so
  ``retry_after_s`` is ``math.inf``.  It is also ``math.inf`` when the wait is
  too large for a float.

Errors
------
All invalid input raises :class:`ValueError`.  Wrong types raise
:class:`InputTypeError`, which is both a ``TypeError`` and a ``ValueError``.

:class:`Decision`, :class:`RejectionStats` and :class:`SimulationResult` are
output records produced by this module; they do not validate their fields.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

__all__ = [
    "Decision",
    "InputTypeError",
    "RejectionStats",
    "SimulationResult",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate",
]


class InputTypeError(TypeError, ValueError):
    """An argument has the wrong type."""


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``retry_after_s`` is ``0.0`` for admitted requests.  ``remaining`` is the
    possibly fractional number of units still available after this request.
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class RejectionStats:
    """Aggregate counts for a simulated trace."""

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


def _exact(name: str, value: object) -> Fraction:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InputTypeError(f"{name} must be an int or float, got {type(value).__name__}")
    try:
        as_float = float(value)
    except OverflowError:
        raise ValueError(f"{name} is too large") from None
    if not math.isfinite(as_float):
        raise ValueError(f"{name} must be finite")
    if isinstance(value, float):
        return Fraction(float.__repr__(value))
    return Fraction(int(value))


def _positive(name: str, value: object) -> Fraction:
    number = _exact(name, value)
    if number <= 0:
        raise ValueError(f"{name} must be greater than zero")
    return number


def _monotonic(name: str, value: object, last: Fraction | None) -> Fraction:
    now = _exact(name, value)
    if last is not None and now < last:
        raise ValueError(f"{name} must not be earlier than the previous timestamp")
    return now


def _ceil_float(value: Fraction) -> float:
    try:
        result = float(value)
    except OverflowError:
        return math.inf
    while math.isfinite(result) and Fraction(repr(result)) < value:
        result = math.nextafter(result, math.inf)
    return result


class TokenBucket:
    """Token-bucket limiter that starts full.

    Raises ``ValueError`` if ``capacity`` or ``rate_per_s`` is not a positive
    finite number (:class:`InputTypeError` for wrong types).
    """

    def __init__(self, capacity: float, rate_per_s: float) -> None:
        self._capacity = _positive("capacity", capacity)
        self._rate = _positive("rate_per_s", rate_per_s)
        self._tokens = self._capacity
        self._last: Fraction | None = None

    def allow(self, timestamp: float) -> Decision:
        """Decide one request made at ``timestamp``.

        Raises ``ValueError`` if ``timestamp`` is not finite or is earlier than
        the previous one (:class:`InputTypeError` for wrong types).  A raising
        call leaves the limiter unchanged.
        """
        now = _monotonic("timestamp", timestamp, self._last)
        if self._last is not None:
            refill = (now - self._last) * self._rate
            self._tokens = min(self._capacity, self._tokens + refill)
        self._last = now
        allowed = self._tokens >= 1
        retry = 0.0
        if allowed:
            self._tokens -= 1
        elif self._capacity < 1:
            retry = math.inf
        else:
            retry = _ceil_float((1 - self._tokens) / self._rate)
        return Decision(float(timestamp), allowed, retry, float(self._tokens))


class SlidingWindowCounter:
    """Sliding-window-counter limiter with windows aligned to timestamp zero.

    Raises ``ValueError`` if ``limit`` or ``window_s`` is not a positive finite
    number (:class:`InputTypeError` for wrong types).
    """

    def __init__(self, limit: float, window_s: float) -> None:
        self._limit = _positive("limit", limit)
        self._window = _positive("window_s", window_s)
        self._index = 0
        self._previous = 0
        self._current = 0
        self._last: Fraction | None = None

    def allow(self, timestamp: float) -> Decision:
        """Decide one request made at ``timestamp``.

        Raises ``ValueError`` if ``timestamp`` is not finite or is earlier than
        the previous one (:class:`InputTypeError` for wrong types).  A raising
        call leaves the limiter unchanged.
        """
        now = _monotonic("timestamp", timestamp, self._last)
        index = now // self._window
        if index != self._index:
            self._previous = self._current if index == self._index + 1 else 0
            self._current = 0
            self._index = index
        self._last = now
        elapsed = now - index * self._window
        estimate = self._previous * (1 - elapsed / self._window) + self._current
        allowed = estimate + 1 <= self._limit
        retry = 0.0
        if allowed:
            self._current += 1
            estimate += 1
        else:
            retry = self._retry_after(elapsed)
        remaining = max(Fraction(0), self._limit - estimate)
        return Decision(float(timestamp), allowed, retry, float(remaining))

    def _retry_after(self, elapsed: Fraction) -> float:
        if self._limit < 1:
            return math.inf
        spare = self._limit - 1
        if self._current <= spare:
            # The previous window's weight decays enough within this window.
            target = self._window * (1 - (spare - self._current) / self._previous)
            return _ceil_float(target - elapsed)
        # Wait for the next window, where the current count starts to decay.
        target = self._window * (1 - spare / self._current)
        return _ceil_float(self._window - elapsed + target)


def simulate(
    limiter: TokenBucket | SlidingWindowCounter, timestamps: Sequence[float]
) -> SimulationResult:
    """Run a request trace through ``limiter``, updating its state.

    ``timestamps`` is a non-empty list, tuple or other sequence of
    non-decreasing finite numbers, none earlier than the limiter's last
    request.  The whole trace is validated first, so a raising call leaves the
    limiter unchanged.

    Raises ``ValueError`` for an empty, non-finite or out-of-order trace and
    :class:`InputTypeError` for a wrong limiter, container or element type.
    """
    if not isinstance(limiter, (TokenBucket, SlidingWindowCounter)):
        raise InputTypeError("limiter must be a TokenBucket or SlidingWindowCounter")
    if not isinstance(timestamps, Sequence) or isinstance(timestamps, (str, bytes, bytearray)):
        raise InputTypeError("timestamps must be a sequence of numbers")
    trace = tuple(timestamps)
    if not trace:
        raise ValueError("timestamps must not be empty")
    last = limiter._last
    for position, value in enumerate(trace):
        last = _monotonic(f"timestamps[{position}]", value, last)

    decisions = tuple(limiter.allow(value) for value in trace)
    retries = [item.retry_after_s for item in decisions if not item.allowed]
    stats = RejectionStats(
        total=len(decisions),
        allowed=len(decisions) - len(retries),
        rejected=len(retries),
        rejection_rate=len(retries) / len(decisions),
        max_retry_after_s=max(retries, default=0.0),
    )
    return SimulationResult(decisions, stats)
