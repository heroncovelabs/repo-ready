"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven only by explicit timestamps in seconds
(the wall clock is never read):

* :class:`TokenBucket` starts full, refills continuously at ``rate`` tokens per
  second up to ``capacity`` and spends one token per allowed request.
* :class:`SlidingWindowCounter` counts allowed requests in fixed windows of
  ``window_s`` seconds, aligned to multiples of ``window_s`` from timestamp 0.
  It admits a request when ``previous * (1 - elapsed_fraction) + current + 1``
  does not exceed ``limit``.

Arithmetic is exact: each float is read as its shortest decimal form (``0.1``
means one tenth), so refill boundaries do not drift.

Numbers must be ``int`` or ``float`` (``bool`` is rejected) and finite.
Timestamps may be negative but must never decrease; equal timestamps form a
burst.  Invalid values raise ``ValueError``.  Wrong types raise
:class:`RateLimitTypeError`, which is both a ``TypeError`` and a ``ValueError``.

Deliberate limits: every request costs exactly one unit, denied requests
consume nothing, a limiter models a single quota key, and it is not
thread-safe.  A ``capacity`` or ``limit`` below 1 is valid but can never admit
a request, so ``retry_after_s`` is then ``math.inf``.  It is also ``math.inf``
when the delay is too large for a float.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction


class RateLimitTypeError(TypeError, ValueError):
    """An argument has the wrong type."""


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``retry_after_s`` is 0.0 for an allowed request.  For a denied one it is the
    delay, rounded up to a float, after which a request would be admitted if no
    other request arrived first.  ``remaining`` is the unused quota after the
    decision: tokens for a bucket, ``limit`` minus the weighted count (never
    below 0) for a sliding window.
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationStats:
    """Aggregate counts for a simulated trace.

    ``rejection_rate`` is ``rejected / total`` and ``max_retry_after_s`` is the
    largest ``retry_after_s`` of any decision (0.0 if nothing was rejected).
    """

    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions, in trace order, with their aggregate statistics."""

    decisions: tuple[Decision, ...]
    stats: SimulationStats


def _exact(name: str, value: object) -> Fraction:
    """Return ``value`` as an exact fraction after checking type and finiteness."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RateLimitTypeError(f"{name} must be an int or float")
    try:
        as_float = float(value)
    except OverflowError:
        raise ValueError(f"{name} is too large") from None
    if not math.isfinite(as_float):
        raise ValueError(f"{name} must be finite")
    if isinstance(value, int):
        return Fraction(int(value))
    return Fraction(float.__repr__(as_float))


def _positive(name: str, value: object) -> Fraction:
    number = _exact(name, value)
    if number <= 0:
        raise ValueError(f"{name} must be positive")
    return number


def _round_up(delay: Fraction) -> float:
    """Return a float whose decimal reading is not less than ``delay``."""
    try:
        result = float(delay)
    except OverflowError:
        return math.inf
    while math.isfinite(result) and Fraction(repr(result)) < delay:
        result = math.nextafter(result, math.inf)
    return result


class _Limiter:
    """Timestamp ordering and trace simulation shared by both limiters."""

    _last: Fraction | None = None

    def allow(self, timestamp: float) -> Decision:
        """Decide one request at ``timestamp`` seconds and update the state.

        Raises :class:`RateLimitTypeError` if ``timestamp`` is not a number and
        ``ValueError`` if it is not finite or precedes the previous request.
        The state is unchanged when an error is raised.
        """
        now = _exact("timestamp", timestamp)
        if self._last is not None and now < self._last:
            raise ValueError("timestamp must not decrease")
        allowed, delay, remaining = self._decide(now)
        self._last = now
        return Decision(
            timestamp=float(timestamp),
            allowed=allowed,
            retry_after_s=math.inf if delay is None else _round_up(delay),
            remaining=float(remaining),
        )

    def simulate(self, timestamps: Sequence[float]) -> SimulationResult:
        """Run a whole trace against a fresh limiter with the same settings.

        The limiter's own state is neither used nor changed.  The entire trace
        is validated before any request is decided.  Raises
        :class:`RateLimitTypeError` if ``timestamps`` is not a non-text sequence
        or holds a non-number, and ``ValueError`` if it is empty, holds a
        non-finite value or decreases.
        """
        if isinstance(timestamps, (str, bytes, bytearray, memoryview)) or not isinstance(
            timestamps, Sequence
        ):
            raise RateLimitTypeError("timestamps must be a sequence of numbers")
        trace = tuple(timestamps)
        if not trace:
            raise ValueError("timestamps must not be empty")
        exact = [_exact(f"timestamps[{index}]", value) for index, value in enumerate(trace)]
        if any(later < earlier for earlier, later in zip(exact, exact[1:])):
            raise ValueError("timestamps must not decrease")

        limiter = self._fresh()
        decisions = tuple(limiter.allow(value) for value in trace)
        rejected = sum(not decision.allowed for decision in decisions)
        stats = SimulationStats(
            total=len(decisions),
            allowed=len(decisions) - rejected,
            rejected=rejected,
            rejection_rate=rejected / len(decisions),
            max_retry_after_s=max(decision.retry_after_s for decision in decisions),
        )
        return SimulationResult(decisions=decisions, stats=stats)

    def _decide(self, now: Fraction) -> tuple[bool, Fraction | None, Fraction]:
        """Return ``(allowed, delay or None for never, remaining)``."""
        raise NotImplementedError

    def _fresh(self) -> _Limiter:
        raise NotImplementedError


class TokenBucket(_Limiter):
    """Token bucket holding up to ``capacity`` tokens, refilled at ``rate``/s."""

    def __init__(self, rate: float, capacity: float) -> None:
        """Create a full bucket.

        Raises :class:`RateLimitTypeError` for a non-number and ``ValueError``
        unless both arguments are finite and positive.
        """
        self._rate = _positive("rate", rate)
        self._capacity = _positive("capacity", capacity)
        self._tokens = self._capacity

    def _fresh(self) -> TokenBucket:
        fresh = TokenBucket(1, 1)
        fresh._rate = self._rate
        fresh._capacity = fresh._tokens = self._capacity
        return fresh

    def _decide(self, now: Fraction) -> tuple[bool, Fraction | None, Fraction]:
        if self._last is not None:
            refill = (now - self._last) * self._rate
            self._tokens = min(self._capacity, self._tokens + refill)
        if self._tokens >= 1:
            self._tokens -= 1
            return True, Fraction(0), self._tokens
        delay = None if self._capacity < 1 else (1 - self._tokens) / self._rate
        return False, delay, self._tokens


class SlidingWindowCounter(_Limiter):
    """Weighted two-window counter allowing about ``limit`` requests per window."""

    def __init__(self, limit: float, window_s: float) -> None:
        """Create an empty counter.

        Raises :class:`RateLimitTypeError` for a non-number and ``ValueError``
        unless both arguments are finite and positive.
        """
        self._limit = _positive("limit", limit)
        self._window = _positive("window_s", window_s)
        self._index = 0
        self._previous = 0
        self._current = 0

    def _fresh(self) -> SlidingWindowCounter:
        fresh = SlidingWindowCounter(1, 1)
        fresh._limit = self._limit
        fresh._window = self._window
        return fresh

    def _decide(self, now: Fraction) -> tuple[bool, Fraction | None, Fraction]:
        index = math.floor(now / self._window)
        if index != self._index:
            self._previous = self._current if index == self._index + 1 else 0
            self._current = 0
            self._index = index
        elapsed = now / self._window - index
        estimate = self._previous * (1 - elapsed) + self._current
        if estimate + 1 <= self._limit:
            self._current += 1
            return True, Fraction(0), max(self._limit - estimate - 1, Fraction(0))
        remaining = max(self._limit - estimate, Fraction(0))
        return False, self._delay(now), remaining

    def _delay(self, now: Fraction) -> Fraction | None:
        """Return the time until a denied request at ``now`` would be admitted."""
        spare = self._limit - 1
        if spare < 0:
            return None
        if self._current <= spare:
            # The previous window's weight decays enough within this window.
            position = self._index + 1 - (spare - self._current) / self._previous
        else:
            # This window is full: wait for its weight to decay in the next one.
            position = self._index + 2 - spare / self._current
        return position * self._window - now
