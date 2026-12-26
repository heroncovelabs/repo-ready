"""Deterministic token-bucket and sliding-window-counter rate-limit simulators.

Time comes only from explicit timestamps in seconds; no clock is ever read.
Timestamps within one limiter must be non-decreasing (equal values model a
burst).  Any finite ``int`` or ``float`` timestamp is accepted, including
negative ones.

Arithmetic is exact: a ``float`` is read as its shortest decimal form, so
``0.3 - 0.2`` is exactly one tenth and refills do not drift.

Deliberate limits:

* every request costs exactly one unit;
* ``capacity`` and ``limit`` are integers from 1 to :data:`MAX_CAPACITY`;
* numbers must lie within the finite ``float`` range;
* a ``retry_after_s`` too large for a ``float`` is reported as ``math.inf``;
* traces must be non-empty sequences (generators are not accepted);
* limiters are not thread-safe.

Invalid values raise ``ValueError``.  Wrong types raise
:class:`RateLimitTypeError`, which is both a ``TypeError`` and a
``ValueError``.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

MAX_CAPACITY = 10**15


class RateLimitTypeError(TypeError, ValueError):
    """An argument has the wrong type."""


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``retry_after_s`` is ``0.0`` for an allowed request.  For a denied one it
    is the delay after which a request would be allowed, provided no other
    request is admitted first.  ``remaining`` is the unused quota after this
    request (fractional while refilling or while a window slides).
    """

    timestamp_s: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions of a trace and their rejection statistics."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_consecutive_rejected: int
    max_retry_after_s: float


class _Limiter:
    """Shared timestamp validation, ordering and trace simulation."""

    def __init__(self) -> None:
        self._last: Fraction | None = None

    def allow(self, timestamp_s: float) -> Decision:
        """Decide one request arriving at ``timestamp_s``.

        Raises ``RateLimitTypeError`` if the timestamp is not an ``int`` or
        ``float``, and ``ValueError`` if it is not finite or is earlier than
        the previous request.  A rejected argument leaves the state unchanged.
        """
        now = _number(timestamp_s, "timestamp_s")
        if self._last is not None and now < self._last:
            raise ValueError("timestamp_s must not be earlier than the previous one")
        return self._apply(timestamp_s, now)

    def simulate(self, timestamps_s: Sequence[float]) -> SimulationResult:
        """Run a non-empty trace of timestamps through this limiter.

        The limiter keeps its state afterwards.  The whole trace is validated
        first, so an invalid trace changes nothing.  Raises
        ``RateLimitTypeError`` if the trace is not a sequence of numbers, and
        ``ValueError`` if it is empty, holds a non-finite value, decreases, or
        starts before the previous request.
        """
        if isinstance(timestamps_s, (str, bytes, bytearray)) or not isinstance(
            timestamps_s, Sequence
        ):
            raise RateLimitTypeError("timestamps_s must be a sequence of numbers")
        trace = tuple(timestamps_s)
        if not trace:
            raise ValueError("timestamps_s must not be empty")
        parsed = []
        previous = self._last
        for index, value in enumerate(trace):
            now = _number(value, f"timestamps_s[{index}]")
            if previous is not None and now < previous:
                raise ValueError(f"timestamps_s[{index}] is out of order")
            parsed.append(now)
            previous = now

        decisions = tuple(self._apply(value, now) for value, now in zip(trace, parsed))
        rejected = 0
        streak = 0
        longest = 0
        for decision in decisions:
            streak = 0 if decision.allowed else streak + 1
            longest = max(longest, streak)
            rejected += not decision.allowed
        return SimulationResult(
            decisions=decisions,
            total=len(decisions),
            allowed=len(decisions) - rejected,
            rejected=rejected,
            rejection_rate=rejected / len(decisions),
            max_consecutive_rejected=longest,
            max_retry_after_s=max(decision.retry_after_s for decision in decisions),
        )

    def _apply(self, timestamp_s: float, now: Fraction) -> Decision:
        """Update the state for a validated timestamp."""
        retry_at, remaining = self._decide(now)
        self._last = now
        timestamp = float(timestamp_s)
        return Decision(
            timestamp_s=timestamp_s,
            allowed=retry_at is None,
            retry_after_s=0.0 if retry_at is None else _delay(timestamp, retry_at),
            remaining=float(remaining),
        )

    def _decide(self, now: Fraction) -> tuple[Fraction | None, Fraction]:
        """Return ``(retry_at, remaining)``; ``retry_at`` is ``None`` if allowed."""
        raise NotImplementedError


class TokenBucket(_Limiter):
    """Bucket that starts full and refills continuously up to ``capacity``."""

    def __init__(self, capacity: int, refill_rate_per_s: float) -> None:
        """Create a bucket.

        Raises ``RateLimitTypeError`` for wrong types, and ``ValueError`` if
        ``capacity`` is outside 1..``MAX_CAPACITY`` or ``refill_rate_per_s``
        is not finite and positive.
        """
        super().__init__()
        self._capacity = _count(capacity, "capacity")
        self._rate = _positive(refill_rate_per_s, "refill_rate_per_s")
        self._tokens = Fraction(self._capacity)

    def _decide(self, now: Fraction) -> tuple[Fraction | None, Fraction]:
        if self._last is not None:
            refill = (now - self._last) * self._rate
            self._tokens = min(Fraction(self._capacity), self._tokens + refill)
        if self._tokens >= 1:
            self._tokens -= 1
            return None, self._tokens
        return now + (1 - self._tokens) / self._rate, self._tokens


class SlidingWindowCounter(_Limiter):
    """Approximate sliding window built from two fixed-window counters.

    Windows are aligned to multiples of ``window_s`` from time zero.  The
    estimated usage is the current window's count plus the previous window's
    count weighted by the share of it still covered by the sliding window.  A
    request is allowed if the estimate plus one does not exceed ``limit``.
    Denied requests are not counted.
    """

    def __init__(self, limit: int, window_s: float) -> None:
        """Create a counter.

        Raises ``RateLimitTypeError`` for wrong types, and ``ValueError`` if
        ``limit`` is outside 1..``MAX_CAPACITY`` or ``window_s`` is not finite
        and positive.
        """
        super().__init__()
        self._limit = _count(limit, "limit")
        self._window = _positive(window_s, "window_s")
        self._index = 0
        self._current = 0
        self._previous = 0

    def _decide(self, now: Fraction) -> tuple[Fraction | None, Fraction]:
        index = math.floor(now / self._window)
        if index != self._index:
            self._previous = self._current if index == self._index + 1 else 0
            self._current = 0
            self._index = index
        start = index * self._window
        overlap = 1 - (now - start) / self._window
        estimate = self._previous * overlap + self._current
        if estimate + 1 <= self._limit:
            self._current += 1
            return None, self._limit - estimate - 1
        spare = self._limit - 1 - self._current
        if spare >= 0:
            # The previous window's weight decays enough within this window.
            retry_at = start + self._window * (1 - Fraction(spare, self._previous))
        else:
            # This window is full: wait for its weight to decay in the next one.
            fraction = 1 - Fraction(self._limit - 1, self._current)
            retry_at = start + self._window * (1 + fraction)
        return retry_at, self._limit - estimate


def _number(value: object, name: str) -> Fraction:
    """Return a finite ``int`` or ``float`` as an exact fraction."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RateLimitTypeError(f"{name} must be an int or float")
    if isinstance(value, int):
        if abs(value) > sys.float_info.max:
            raise ValueError(f"{name} is outside the float range")
        return Fraction(int(value))
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return Fraction(float.__repr__(value))


def _positive(value: object, name: str) -> Fraction:
    """Return a finite positive number as an exact fraction."""
    number = _number(value, name)
    if number <= 0:
        raise ValueError(f"{name} must be positive")
    return number


def _count(value: object, name: str) -> int:
    """Return an integer within 1..``MAX_CAPACITY``."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise RateLimitTypeError(f"{name} must be an int")
    if not 1 <= value <= MAX_CAPACITY:
        raise ValueError(f"{name} must be between 1 and {MAX_CAPACITY}")
    return int(value)


def _to_float(value: Fraction) -> float:
    """Convert to ``float``, saturating to infinity when out of range."""
    try:
        return float(value)
    except OverflowError:
        return math.inf if value > 0 else -math.inf


def _delay(now: float, retry_at: Fraction) -> float:
    """Return a delay such that ``now + delay`` is not before ``retry_at``.

    Rounds upward, so retrying after exactly this delay is not too early.
    """
    target = _to_float(retry_at)
    while math.isfinite(target) and Fraction(repr(target)) < retry_at:
        target = math.nextafter(target, math.inf)
    delay = target - now
    while math.isfinite(delay) and now + delay < target:
        delay = math.nextafter(delay, math.inf)
    return delay
