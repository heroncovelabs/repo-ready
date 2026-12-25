"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven only by caller-supplied timestamps (in
seconds); no clock is ever read.  Every request costs exactly one token.

:class:`TokenBucket`
    Starts full with ``capacity`` tokens and refills continuously at
    ``refill_rate`` tokens per second, never exceeding ``capacity``.

:class:`SlidingWindowCounter`
    Uses fixed windows of ``window_s`` seconds aligned to timestamp ``0``.  A
    request at ``elapsed`` seconds into the current window is allowed when::

        previous * (1 - elapsed / window_s) + current + 1 <= limit

    where ``previous`` and ``current`` count *allowed* requests only.

Numbers
    Arguments must be ``int`` or ``float`` (``bool`` is rejected) and finite.
    Arithmetic is exact: each float is read as its shortest decimal form, so
    ``0.1`` means one tenth.  Reported floats are rounded from exact values.
    ``retry_after_s`` is rounded upwards so that the float sum
    ``timestamp + retry_after_s`` is admitted if no other request comes first.
    It can therefore exceed the exact wait, noticeably so for timestamps so
    large that neighbouring floats are far apart.

Limits of the model
    A ``capacity`` or ``limit`` below ``1`` is valid but can never admit a
    request; its ``retry_after_s`` is ``None``.  A wait too large for a float
    is reported as ``inf``.

Errors
    Wrong types raise :class:`RateLimitTypeError` (both a ``TypeError`` and a
    ``ValueError``).  Bad values raise ``ValueError``.

Only the Python standard library is used.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

__all__ = [
    "Decision",
    "RateLimitTypeError",
    "RejectionStats",
    "SimulationResult",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate",
]


class RateLimitTypeError(TypeError, ValueError):
    """An argument has the wrong type."""


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``retry_after_s`` is ``0.0`` when allowed, otherwise the wait until a
    request would be admitted (``None`` if never).  ``remaining`` is the
    number of tokens left after this decision and may be fractional.
    """

    timestamp: float
    allowed: bool
    retry_after_s: float | None
    remaining: float


@dataclass(frozen=True)
class RejectionStats:
    """Aggregate statistics for one simulated trace.

    ``max_retry_after_s`` is ``0.0`` without rejections and ``None`` if any
    rejected request can never be admitted.
    """

    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float | None


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions, in trace order, and their statistics."""

    decisions: tuple[Decision, ...]
    stats: RejectionStats


def _number(name: str, value: object) -> Fraction:
    """Return ``value`` as an exact fraction, rejecting non-finite numbers."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RateLimitTypeError(f"{name} must be an int or float, got {type(value).__name__}")
    try:
        as_float = float(value)
    except OverflowError:
        raise ValueError(f"{name} is too large") from None
    if not math.isfinite(as_float):
        raise ValueError(f"{name} must be finite")
    if isinstance(value, int):
        return Fraction(int(value))
    return Fraction(repr(as_float))


def _positive(name: str, value: object) -> Fraction:
    number = _number(name, value)
    if number <= 0:
        raise ValueError(f"{name} must be positive")
    return number


def _round_up(value: Fraction) -> float:
    """Return a float whose decimal form is not below ``value``."""
    try:
        result = float(value)
    except OverflowError:
        return math.inf
    while math.isfinite(result) and Fraction(repr(result)) < value:
        result = math.nextafter(result, math.inf)
    return result


def _retry_after(now: float, instant: Fraction, wait: Fraction) -> float:
    """Return a float wait, at least ``wait``, with ``now + result >= instant``.

    The sum is evaluated in float arithmetic, as a retrying caller would.
    """
    target = _round_up(instant)
    result = _round_up(wait)
    if math.isinf(target):
        return math.inf
    while now + result < target:
        # Small waits have far finer spacing than the sum, so step by the latter.
        result = max(math.nextafter(result, math.inf), result + math.ulp(target) / 4)
    return result


class _Limiter:
    """Timestamp ordering and decision building shared by both limiters."""

    def __init__(self) -> None:
        self._last: Fraction | None = None

    def allow(self, timestamp: float) -> Decision:
        """Decide one request made at ``timestamp`` seconds.

        Negative timestamps and repeats of the previous timestamp are valid.
        Raises ``RateLimitTypeError`` for a non-number and ``ValueError`` for
        a non-finite value or one earlier than the previous request.  A
        rejected argument leaves the limiter unchanged.
        """
        now = _number("timestamp", timestamp)
        if self._last is not None and now < self._last:
            raise ValueError("timestamps must be non-decreasing")
        allowed, wait, remaining = self._decide(now)
        self._last = now
        if allowed:
            retry_after: float | None = 0.0
        else:
            retry_after = None if wait is None else _retry_after(float(timestamp), now + wait, wait)
        return Decision(float(timestamp), allowed, retry_after, float(remaining))

    def _decide(self, now: Fraction) -> tuple[bool, Fraction | None, Fraction]:
        """Return ``(allowed, wait_if_denied, remaining)`` and update state."""
        raise NotImplementedError


class TokenBucket(_Limiter):
    """Token bucket holding at most ``capacity`` tokens.

    Raises ``RateLimitTypeError`` for non-numbers and ``ValueError`` unless
    both arguments are finite and positive.
    """

    def __init__(self, capacity: float, refill_rate: float) -> None:
        super().__init__()
        self._capacity = _positive("capacity", capacity)
        self._rate = _positive("refill_rate", refill_rate)
        self._tokens = self._capacity

    def _decide(self, now: Fraction) -> tuple[bool, Fraction | None, Fraction]:
        if self._last is not None:
            refill = (now - self._last) * self._rate
            self._tokens = min(self._capacity, self._tokens + refill)
        if self._tokens >= 1:
            self._tokens -= 1
            return True, None, self._tokens
        wait = None if self._capacity < 1 else (1 - self._tokens) / self._rate
        return False, wait, self._tokens


class SlidingWindowCounter(_Limiter):
    """Sliding-window counter allowing about ``limit`` requests per window.

    Raises ``RateLimitTypeError`` for non-numbers and ``ValueError`` unless
    both arguments are finite and positive.
    """

    def __init__(self, limit: float, window_s: float) -> None:
        super().__init__()
        self._limit = _positive("limit", limit)
        self._window = _positive("window_s", window_s)
        self._index = 0
        self._previous = 0
        self._current = 0

    def _decide(self, now: Fraction) -> tuple[bool, Fraction | None, Fraction]:
        index = math.floor(now / self._window)
        if index != self._index:
            self._previous = self._current if index == self._index + 1 else 0
            self._current = 0
            self._index = index
        elapsed = now - index * self._window
        weighted = self._previous * (1 - elapsed / self._window)
        estimate = weighted + self._current
        if estimate + 1 <= self._limit:
            self._current += 1
            return True, None, self._limit - estimate - 1
        wait = None if self._limit < 1 else self._admission_time() - now
        return False, wait, max(Fraction(0), self._limit - estimate)

    def _admission_time(self) -> Fraction:
        """Earliest time a denied request fits, given ``limit >= 1``."""
        spare = self._limit - 1 - self._current
        if spare >= 0:
            # The previous window's weight decays enough within this window.
            start = self._index * self._window
            return start + self._window * (1 - spare / self._previous)
        # The current count must itself decay during the next window.
        start = (self._index + 1) * self._window
        return start + self._window * (1 - (self._limit - 1) / self._current)


def simulate(
    limiter: TokenBucket | SlidingWindowCounter, timestamps: Sequence[float]
) -> SimulationResult:
    """Run a request trace through ``limiter``, which keeps the resulting state.

    ``timestamps`` must be a non-empty, non-decreasing sequence (such as a
    list or tuple) of finite numbers, not earlier than any request the limiter
    has already seen.  The whole trace is validated before any request is
    applied.  Raises ``RateLimitTypeError`` for wrong types and ``ValueError``
    for an empty, unordered or non-finite trace.
    """
    if not isinstance(limiter, (TokenBucket, SlidingWindowCounter)):
        raise RateLimitTypeError("limiter must be a TokenBucket or SlidingWindowCounter")
    if isinstance(timestamps, (str, bytes, bytearray)) or not isinstance(timestamps, Sequence):
        raise RateLimitTypeError("timestamps must be a sequence of numbers")
    trace = tuple(timestamps)
    if not trace:
        raise ValueError("timestamps must not be empty")
    previous = limiter._last
    for position, value in enumerate(trace):
        now = _number(f"timestamps[{position}]", value)
        if previous is not None and now < previous:
            raise ValueError(f"timestamps[{position}] is earlier than the preceding request")
        previous = now

    decisions = tuple(limiter.allow(value) for value in trace)
    denied = [d.retry_after_s for d in decisions if not d.allowed]
    waits = [wait for wait in denied if wait is not None]
    longest = None if len(waits) != len(denied) else max(waits, default=0.0)
    stats = RejectionStats(
        total=len(decisions),
        allowed=len(decisions) - len(denied),
        rejected=len(denied),
        rejection_rate=len(denied) / len(decisions),
        max_retry_after_s=longest,
    )
    return SimulationResult(decisions, stats)
