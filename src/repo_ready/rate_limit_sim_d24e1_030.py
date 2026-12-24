"""Deterministic token-bucket and sliding-window-counter simulators for API quotas.

Both limiters are driven only by the timestamps (in seconds) passed to them.
Timestamps may be any finite number, including negative ones, and must never
decrease; equal timestamps model a burst.  Arithmetic is exact
(:class:`fractions.Fraction`) on the binary values of the given floats, so
refills never accumulate rounding drift and no tolerance is applied.

``retry_after_s`` is ``0.0`` for an allowed request.  For a denied one it is a
delay such that a request at ``timestamp + retry_after_s`` (float addition) is
allowed if no other request intervenes.  It is ``math.inf`` when that instant
is beyond the float range.  ``remaining`` is rounded down to a float.

Invalid values raise :class:`ValueError`.  Wrong types raise
:class:`RateLimitTypeError`, which is both a ``TypeError`` and a
``ValueError``.  A rejected call leaves the limiter unchanged.

Deliberate limits: every request costs one unit; capacities and limits are
integers from 1 to :data:`MAX_CAPACITY`; numbers must be ``int`` or ``float``
(not ``bool``), and integers must be exactly representable as floats.
Sliding-window buckets are aligned to timestamp ``0``.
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
    """Outcome of one request; ``remaining`` is the quota left afterwards."""

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class RejectionStats:
    """Aggregate statistics for one simulated trace."""

    total: int
    allowed: int
    denied: int
    rejection_rate: float
    max_retry_after_s: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions, in trace order, and their aggregate statistics."""

    decisions: tuple[Decision, ...]
    stats: RejectionStats


class _Limiter:
    """Shared timestamp validation and decision building."""

    def __init__(self) -> None:
        self._last: float | None = None

    def check(self, timestamp: float) -> Decision:
        """Decide one request made at ``timestamp`` and update the state.

        Raises ``RateLimitTypeError`` if ``timestamp`` is not a number, and
        ``ValueError`` if it is not finite, not exactly representable as a
        float, or earlier than the previous request.
        """
        now = _number(timestamp, "timestamp")
        if self._last is not None and now < self._last:
            raise ValueError("timestamps must not decrease")
        self._last = now
        allowed, remaining, ready = self._admit(Fraction(now))
        return Decision(
            timestamp=now,
            allowed=allowed,
            retry_after_s=0.0 if ready is None else _delay(now, ready),
            remaining=_float_down(remaining),
        )

    def _admit(self, now: Fraction) -> tuple[bool, Fraction, Fraction | None]:
        """Return ``(allowed, remaining, ready_time_if_denied)``."""
        raise NotImplementedError


class TokenBucket(_Limiter):
    """A bucket that starts full and refills continuously up to ``capacity``."""

    def __init__(self, capacity: int, refill_rate: float) -> None:
        """Create a bucket refilling ``refill_rate`` tokens per second.

        Raises ``RateLimitTypeError`` for a non-integer ``capacity`` or a
        non-numeric ``refill_rate``, and ``ValueError`` if ``capacity`` is
        outside ``1..MAX_CAPACITY`` or ``refill_rate`` is not positive and
        finite.
        """
        super().__init__()
        self._capacity = _capacity(capacity, "capacity")
        self._rate = Fraction(_positive(refill_rate, "refill_rate"))
        self._tokens = Fraction(self._capacity)
        self._updated: Fraction | None = None

    def _admit(self, now: Fraction) -> tuple[bool, Fraction, Fraction | None]:
        if self._updated is not None:
            refill = (now - self._updated) * self._rate
            self._tokens = min(Fraction(self._capacity), self._tokens + refill)
        self._updated = now
        if self._tokens >= 1:
            self._tokens -= 1
            return True, self._tokens, None
        return False, self._tokens, now + (1 - self._tokens) / self._rate


class SlidingWindowCounter(_Limiter):
    """Approximate a sliding window with two adjacent fixed-window counters.

    The estimated usage is the current window's count plus the previous
    window's count weighted by the fraction of it still inside the sliding
    window.  A request is allowed if the estimate plus one does not exceed
    ``limit``.  Denied requests are not counted.
    """

    def __init__(self, limit: int, window_s: float) -> None:
        """Allow about ``limit`` requests per ``window_s`` seconds.

        Raises ``RateLimitTypeError`` for a non-integer ``limit`` or a
        non-numeric ``window_s``, and ``ValueError`` if ``limit`` is outside
        ``1..MAX_CAPACITY`` or ``window_s`` is not positive and finite.
        """
        super().__init__()
        self._limit = _capacity(limit, "limit")
        self._window = Fraction(_positive(window_s, "window_s"))
        self._index: int | None = None
        self._current = 0
        self._previous = 0

    def _admit(self, now: Fraction) -> tuple[bool, Fraction, Fraction | None]:
        index = now // self._window
        if index != self._index:
            adjacent = self._index is not None and index == self._index + 1
            self._previous = self._current if adjacent else 0
            self._current = 0
            self._index = index
        start = index * self._window
        weight = 1 - (now - start) / self._window
        estimate = self._previous * weight + self._current
        if estimate + 1 <= self._limit:
            self._current += 1
            return True, self._limit - estimate - 1, None

        spare = self._limit - 1 - self._current
        if spare >= 0:
            # The previous window's weight decays enough within this window.
            ready = start + (1 - Fraction(spare, self._previous)) * self._window
        else:
            # This window is full; wait for its weight to decay in the next.
            fraction = 1 - Fraction(self._limit - 1, self._current)
            ready = start + (1 + fraction) * self._window
        return False, self._limit - estimate, ready


def simulate(
    limiter: TokenBucket | SlidingWindowCounter, timestamps: Sequence[float]
) -> SimulationResult:
    """Run a request trace through ``limiter``, continuing from its state.

    The whole trace is validated before any request is applied.  An empty
    trace is rejected.

    Raises ``RateLimitTypeError`` if ``limiter`` is not one of the two
    limiters, ``timestamps`` is not a non-string sequence, or an item is not a
    number.  Raises ``ValueError`` if the trace is empty, an item is not
    finite or not exactly representable, or the timestamps decrease (also
    relative to the limiter's previous request).
    """
    if not isinstance(limiter, (TokenBucket, SlidingWindowCounter)):
        raise RateLimitTypeError("limiter must be a TokenBucket or SlidingWindowCounter")
    if isinstance(timestamps, (str, bytes, bytearray)) or not isinstance(
        timestamps, Sequence
    ):
        raise RateLimitTypeError("timestamps must be a sequence of numbers")
    trace = [_number(item, "timestamp") for item in timestamps]
    if not trace:
        raise ValueError("timestamps must not be empty")
    previous = limiter._last
    for now in trace:
        if previous is not None and now < previous:
            raise ValueError("timestamps must not decrease")
        previous = now

    decisions = tuple(limiter.check(now) for now in trace)
    denied = sum(not decision.allowed for decision in decisions)
    stats = RejectionStats(
        total=len(decisions),
        allowed=len(decisions) - denied,
        denied=denied,
        rejection_rate=denied / len(decisions),
        max_retry_after_s=max(decision.retry_after_s for decision in decisions),
    )
    return SimulationResult(decisions=decisions, stats=stats)


def _number(value: object, name: str) -> float:
    """Return ``value`` as a finite float without changing its value."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RateLimitTypeError(f"{name} must be an int or float")
    try:
        result = float(value)
    except OverflowError:
        raise ValueError(f"{name} is outside the float range") from None
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    if result != value:
        raise ValueError(f"{name} is not exactly representable as a float")
    return result


def _positive(value: object, name: str) -> float:
    result = _number(value, name)
    if result <= 0:
        raise ValueError(f"{name} must be positive")
    return result


def _capacity(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise RateLimitTypeError(f"{name} must be an integer")
    if not 1 <= value <= MAX_CAPACITY:
        raise ValueError(f"{name} must be between 1 and {MAX_CAPACITY}")
    return value


def _float_down(value: Fraction) -> float:
    """Return the largest float not greater than ``value``."""
    result = float(value)
    return math.nextafter(result, -math.inf) if result > value else result


def _delay(now: float, ready: Fraction) -> float:
    """Return a float delay from ``now`` that reaches the exact time ``ready``."""
    try:
        target = float(ready)
    except OverflowError:
        return math.inf
    if target < ready:
        target = math.nextafter(target, math.inf)
    delay = target - now
    while now + delay < target:
        delay = math.nextafter(delay, math.inf)
    return delay
