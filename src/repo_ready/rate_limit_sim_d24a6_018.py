"""Deterministic rate-limit simulators for API quotas.

Two limiters are driven purely by timestamps (in seconds) supplied by the
caller; no clock is ever read:

- :class:`TokenBucket` starts full, refills continuously at ``refill_rate``
  tokens per second up to ``capacity``, and spends one token per request.
- :class:`SlidingWindowCounter` uses windows aligned to whole multiples of
  ``window_s`` and estimates the usage of the trailing window as
  ``previous * (1 - elapsed / window_s) + current``. A request is allowed when
  the estimate plus one does not exceed ``limit``.

:func:`simulate` runs a request trace through either limiter.

Arithmetic is exact: every number is converted to ``float`` and then read as
the shortest decimal that represents it, so ``0.1`` means one tenth and no
refill is lost to binary rounding.

``retry_after_s`` is ``0.0`` for an allowed request. For a denied request it is
the delay after which the same request would be allowed if nothing else were
admitted in between. It is ``None`` when the request can never be allowed
(capacity or limit below one) and ``math.inf`` when the delay is too large for
a ``float``.

Errors: every invalid argument raises :class:`ValueError`. Wrong types raise
:class:`ArgumentTypeError`, which is both a ``ValueError`` and a ``TypeError``.
A call that raises leaves the limiter unchanged.

Deliberate limits: each request costs exactly one unit; numbers must be
``int`` or ``float`` (not ``bool``, ``Decimal`` or ``Fraction``) and finite;
timestamps may be negative but must never decrease (equal values are a burst);
denied requests consume no quota.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction


class ArgumentTypeError(ValueError, TypeError):
    """An argument has the wrong type."""


@dataclass(frozen=True)
class RequestDecision:
    """Outcome of one request.

    ``remaining`` is the quota left after the decision: tokens in the bucket,
    or ``limit`` minus the sliding-window estimate.
    """

    timestamp: float
    allowed: bool
    retry_after_s: float | None
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions and aggregate rejection statistics.

    ``max_retry_after_s`` is the largest numeric delay among rejected requests,
    or ``0.0`` if there is none. ``longest_rejection_streak`` counts consecutive
    rejected requests.
    """

    decisions: tuple[RequestDecision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float
    longest_rejection_streak: int


def _number(value: object, name: str) -> float:
    """Return ``value`` as a finite float or raise ``ValueError``."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ArgumentTypeError(f"{name} must be an int or float, got {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} is too large for a float") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {number}")
    return number


def _positive(value: object, name: str) -> Fraction:
    """Return ``value`` as an exact positive number or raise ``ValueError``."""
    number = _number(value, name)
    if number <= 0:
        raise ValueError(f"{name} must be positive, got {number}")
    return _exact(number)


def _exact(number: float) -> Fraction:
    return Fraction(repr(number))


def _delay(now: float, ready: Fraction) -> float:
    """Smallest practical float delay such that ``now + delay`` reaches ``ready``."""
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


def _check_order(timestamp: float, last: float | None) -> None:
    if last is not None and timestamp < last:
        raise ValueError(f"timestamps must not decrease: {timestamp} follows {last}")


class TokenBucket:
    """Token-bucket limiter that starts full."""

    def __init__(self, capacity: float, refill_rate: float) -> None:
        """Create a bucket.

        Args:
            capacity: Maximum number of tokens; positive and finite.
            refill_rate: Tokens added per second; positive and finite.

        Raises:
            ValueError: If an argument is not positive and finite.
            ArgumentTypeError: If an argument is not an ``int`` or ``float``.
        """
        self._capacity = _positive(capacity, "capacity")
        self._rate = _positive(refill_rate, "refill_rate")
        self._tokens = self._capacity
        self._last: float | None = None

    @property
    def last_timestamp(self) -> float | None:
        """Timestamp of the latest request, or ``None`` before the first."""
        return self._last

    def allow(self, timestamp: float) -> RequestDecision:
        """Decide one request made at ``timestamp``.

        Raises:
            ValueError: If ``timestamp`` is not finite or precedes the last one.
            ArgumentTypeError: If ``timestamp`` is not an ``int`` or ``float``.
        """
        now = _number(timestamp, "timestamp")
        _check_order(now, self._last)
        exact_now = _exact(now)
        tokens = self._tokens
        if self._last is not None:
            refill = (exact_now - _exact(self._last)) * self._rate
            tokens = min(self._capacity, tokens + refill)
        allowed = tokens >= 1
        retry: float | None = 0.0
        if allowed:
            tokens -= 1
        elif self._capacity < 1:
            retry = None
        else:
            retry = _delay(now, exact_now + (1 - tokens) / self._rate)
        self._tokens = tokens
        self._last = now
        return RequestDecision(now, allowed, retry, float(tokens))


class SlidingWindowCounter:
    """Approximate sliding-window limiter based on two fixed-window counters."""

    def __init__(self, limit: float, window_s: float) -> None:
        """Create a limiter.

        Args:
            limit: Requests allowed per sliding window; positive and finite.
            window_s: Window length in seconds; positive and finite.

        Raises:
            ValueError: If an argument is not positive and finite.
            ArgumentTypeError: If an argument is not an ``int`` or ``float``.
        """
        self._limit = _positive(limit, "limit")
        self._window = _positive(window_s, "window_s")
        self._index = 0
        self._previous = 0
        self._current = 0
        self._last: float | None = None

    @property
    def last_timestamp(self) -> float | None:
        """Timestamp of the latest request, or ``None`` before the first."""
        return self._last

    def allow(self, timestamp: float) -> RequestDecision:
        """Decide one request made at ``timestamp``.

        Raises:
            ValueError: If ``timestamp`` is not finite or precedes the last one.
            ArgumentTypeError: If ``timestamp`` is not an ``int`` or ``float``.
        """
        now = _number(timestamp, "timestamp")
        _check_order(now, self._last)
        exact_now = _exact(now)
        index = exact_now // self._window
        previous, current = self._previous, self._current
        if index != self._index:
            previous = current if index == self._index + 1 else 0
            current = 0
        elapsed = exact_now / self._window - index
        estimate = previous * (1 - elapsed) + current
        allowed = estimate + 1 <= self._limit
        retry: float | None = 0.0
        if allowed:
            current += 1
            estimate += 1
        elif self._limit < 1:
            retry = None
        else:
            retry = _delay(now, self._ready_at(index, previous, current))
        self._index, self._previous, self._current = index, previous, current
        self._last = now
        remaining = max(Fraction(0), self._limit - estimate)
        return RequestDecision(now, allowed, retry, float(remaining))

    def _ready_at(self, index: int, previous: int, current: int) -> Fraction:
        """Earliest time a denied request fits; requires ``limit >= 1``."""
        spare = self._limit - 1
        if current <= spare:
            # The previous window's weight decays enough within this window.
            return (index + 1 - (spare - current) / previous) * self._window
        # The current window alone is too full: wait for it to decay as "previous".
        return (index + 2 - spare / current) * self._window


def simulate(
    limiter: TokenBucket | SlidingWindowCounter, timestamps: Sequence[float]
) -> SimulationResult:
    """Run a request trace through ``limiter``, updating its state.

    The whole trace is validated before any request is applied.

    Args:
        limiter: The limiter to drive; it may already have handled requests.
        timestamps: Non-empty list, tuple or other sequence of non-decreasing
            request times, none earlier than the limiter's last request.

    Raises:
        ValueError: If the trace is empty, decreasing or holds a non-finite value.
        ArgumentTypeError: If an argument or a trace item has the wrong type.
    """
    if not isinstance(limiter, (TokenBucket, SlidingWindowCounter)):
        raise ArgumentTypeError("limiter must be a TokenBucket or SlidingWindowCounter")
    if isinstance(timestamps, (str, bytes, bytearray)) or not isinstance(timestamps, Sequence):
        raise ArgumentTypeError("timestamps must be a sequence of numbers")
    if not timestamps:
        raise ValueError("timestamps must not be empty")
    trace: list[float] = []
    last = limiter.last_timestamp
    for position, item in enumerate(timestamps):
        last_seen = _number(item, f"timestamps[{position}]")
        _check_order(last_seen, last)
        trace.append(last_seen)
        last = last_seen

    decisions = tuple(limiter.allow(moment) for moment in trace)
    rejected = 0
    streak = longest = 0
    max_retry = 0.0
    for decision in decisions:
        if decision.allowed:
            streak = 0
            continue
        rejected += 1
        streak += 1
        longest = max(longest, streak)
        if decision.retry_after_s is not None:
            max_retry = max(max_retry, decision.retry_after_s)
    total = len(decisions)
    return SimulationResult(
        decisions=decisions,
        total=total,
        allowed=total - rejected,
        rejected=rejected,
        rejection_rate=rejected / total,
        max_retry_after_s=max_retry,
        longest_rejection_streak=longest,
    )
