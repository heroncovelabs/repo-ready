"""Deterministic token-bucket and sliding-window-counter rate-limit simulators.

Both limiters are driven only by timestamps (in seconds) that the caller passes
in; no clock is read. Every request costs exactly one unit of quota.

- ``TokenBucket`` starts full, refills continuously at ``refill_rate`` tokens
  per second and never holds more than ``capacity`` tokens.
- ``SlidingWindowCounter`` counts allowed requests in fixed windows of
  ``window_s`` seconds aligned to timestamp 0, and estimates the sliding count
  as ``previous * (1 - elapsed_fraction) + current``. A request is allowed when
  the estimate plus one does not exceed ``limit``.

Numbers may be ``int`` or ``float`` (not ``bool``) and must be finite.
Timestamps may be negative or repeated, but must never decrease. Arithmetic is
exact on the shortest decimal form of each float, so ``0.3 - 0.2`` is ``0.1``.

``retry_after_s`` is the wait, assuming no other requests, until one request
would be allowed. It is rounded up to a float, and is ``0.0`` for allowed
requests. It is ``math.inf`` if the request can never be allowed (capacity or
limit below 1) or the wait is too large for a float. Adding it to a timestamp
in float arithmetic is itself subject to float rounding.

Invalid values raise ``ValueError``. Wrong types raise ``RateLimitTypeError``,
which is both a ``TypeError`` and a ``ValueError``.

Deliberate limits: there are no per-request costs, and ``simulate`` rejects an
empty trace.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Set
from dataclasses import dataclass
from fractions import Fraction


class RateLimitTypeError(TypeError, ValueError):
    """An argument has the wrong type."""


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``remaining`` is the quota left after this decision: tokens in the bucket,
    or ``limit`` minus the sliding estimate (never below zero).
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class RejectionStats:
    """Aggregate figures for one simulated trace."""

    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float
    first_rejected_at: float | None


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions, in trace order, and their aggregate stats."""

    decisions: tuple[Decision, ...]
    stats: RejectionStats


def _finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RateLimitTypeError(f"{name} must be an int or float, not {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError:
        raise ValueError(f"{name} is too large for a float") from None
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {number}")
    return number


def _positive(value: object, name: str) -> float:
    number = _finite(value, name)
    if number <= 0:
        raise ValueError(f"{name} must be positive, got {number}")
    return number


def _exact(number: float) -> Fraction:
    return Fraction(repr(number))


def _round_up(wait: Fraction) -> float:
    try:
        result = float(wait)
    except OverflowError:
        return math.inf
    if _exact(result) < wait:
        result = math.nextafter(result, math.inf)
    return result


def _check_order(timestamp: float, previous: float | None) -> None:
    if previous is not None and timestamp < previous:
        raise ValueError(f"timestamps must not decrease: {timestamp} follows {previous}")


def _check_trace(trace: object, previous: float | None) -> list[float]:
    """Validate a whole trace before any of it is applied to a limiter."""
    if isinstance(trace, (str, bytes, bytearray, Mapping, Set)) or not isinstance(trace, Iterable):
        raise RateLimitTypeError(
            f"trace must be an ordered iterable of timestamps, not {type(trace).__name__}"
        )
    timestamps: list[float] = []
    for index, value in enumerate(trace):
        timestamp = _finite(value, f"trace[{index}]")
        _check_order(timestamp, previous)
        timestamps.append(timestamp)
        previous = timestamp
    if not timestamps:
        raise ValueError("trace must not be empty")
    return timestamps


def _result(decisions: tuple[Decision, ...]) -> SimulationResult:
    rejected = [d for d in decisions if not d.allowed]
    stats = RejectionStats(
        total=len(decisions),
        allowed=len(decisions) - len(rejected),
        rejected=len(rejected),
        rejection_rate=len(rejected) / len(decisions),
        max_retry_after_s=max((d.retry_after_s for d in rejected), default=0.0),
        first_rejected_at=rejected[0].timestamp if rejected else None,
    )
    return SimulationResult(decisions, stats)


class TokenBucket:
    """Token-bucket limiter that starts full."""

    def __init__(self, capacity: float, refill_rate: float) -> None:
        """Create a bucket.

        Raises ``ValueError`` unless both arguments are positive finite numbers
        (``RateLimitTypeError`` for wrong types).
        """
        self._capacity = _exact(_positive(capacity, "capacity"))
        self._rate = _exact(_positive(refill_rate, "refill_rate"))
        self._tokens = self._capacity
        self._last: float | None = None

    def allow(self, timestamp: float) -> Decision:
        """Decide one request at ``timestamp`` and update the bucket.

        Raises ``ValueError`` for a non-finite or decreasing timestamp
        (``RateLimitTypeError`` for wrong types); state is then unchanged.
        """
        now = _finite(timestamp, "timestamp")
        _check_order(now, self._last)
        if self._last is not None:
            elapsed = _exact(now) - _exact(self._last)
            self._tokens = min(self._capacity, self._tokens + elapsed * self._rate)
        self._last = now
        allowed = self._tokens >= 1
        retry = 0.0
        if allowed:
            self._tokens -= 1
        elif self._capacity < 1:
            retry = math.inf
        else:
            retry = _round_up((1 - self._tokens) / self._rate)
        return Decision(now, allowed, retry, float(self._tokens))

    def simulate(self, trace: Iterable[float]) -> SimulationResult:
        """Apply every timestamp in ``trace``, continuing from the current state.

        The whole trace is validated first, so an error changes nothing. Raises
        ``ValueError`` for an empty, non-finite or decreasing trace
        (``RateLimitTypeError`` for wrong types).
        """
        timestamps = _check_trace(trace, self._last)
        return _result(tuple(self.allow(t) for t in timestamps))


class SlidingWindowCounter:
    """Sliding-window-counter limiter over epoch-aligned fixed windows."""

    def __init__(self, limit: float, window_s: float) -> None:
        """Create a limiter allowing about ``limit`` requests per ``window_s``.

        Raises ``ValueError`` unless both arguments are positive finite numbers
        (``RateLimitTypeError`` for wrong types).
        """
        self._limit = _exact(_positive(limit, "limit"))
        self._window = _exact(_positive(window_s, "window_s"))
        self._index = 0
        self._previous = 0
        self._current = 0
        self._last: float | None = None

    def allow(self, timestamp: float) -> Decision:
        """Decide one request at ``timestamp`` and update the counters.

        Raises ``ValueError`` for a non-finite or decreasing timestamp
        (``RateLimitTypeError`` for wrong types); state is then unchanged.
        """
        now = _finite(timestamp, "timestamp")
        _check_order(now, self._last)
        exact_now = _exact(now)
        index = math.floor(exact_now / self._window)
        if index != self._index:
            self._previous = self._current if index == self._index + 1 else 0
            self._current = 0
            self._index = index
        self._last = now
        fraction = exact_now / self._window - index
        estimate = self._previous * (1 - fraction) + self._current
        allowed = estimate + 1 <= self._limit
        retry = 0.0
        if allowed:
            self._current += 1
            estimate += 1
        else:
            retry = self._retry_after(exact_now)
        remaining = max(Fraction(0), self._limit - estimate)
        return Decision(now, allowed, retry, float(remaining))

    def _retry_after(self, now: Fraction) -> float:
        room = self._limit - 1
        if room < 0:
            return math.inf
        if self._current <= room:
            # The previous window's weight decays enough within this window.
            # A denial here implies that the previous count is non-zero.
            position = self._index + 1 - (room - self._current) / self._previous
        else:
            # The current count must first become the previous one and decay.
            position = self._index + 2 - room / self._current
        return _round_up(position * self._window - now)

    def simulate(self, trace: Iterable[float]) -> SimulationResult:
        """Apply every timestamp in ``trace``, continuing from the current state.

        The whole trace is validated first, so an error changes nothing. Raises
        ``ValueError`` for an empty, non-finite or decreasing trace
        (``RateLimitTypeError`` for wrong types).
        """
        timestamps = _check_trace(trace, self._last)
        return _result(tuple(self.allow(t) for t in timestamps))
