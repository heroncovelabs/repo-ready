"""Deterministic rate-limit simulators for API quotas.

:class:`TokenBucket` and :class:`SlidingWindowCounter` decide whether requests
made at explicit timestamps (in seconds) are allowed.  The wall clock is never
read.  Each limiter is stateful: ``allow`` handles one request and ``simulate``
handles a whole trace.  Timestamps must never decrease, including across calls;
equal timestamps model a burst.

Numbers may be ``float`` or ``int`` (``bool`` is rejected) and must be finite.
Arithmetic is exact and reads each float as its shortest decimal form, so
``0.1`` means one tenth and refills do not drift.  ``retry_after_s`` is the
delay after which the same request, with no other request in between, is
allowed: ``timestamp + retry_after_s`` is evaluated in float arithmetic.  It is
``0.0`` for allowed requests and ``math.inf`` when the request can never be
allowed or the delay does not fit in a float.

Deliberate limits:

* every request costs exactly one unit; weighted requests are not modelled;
* a capacity or limit below ``1`` is valid but denies every request;
* an ``int`` that a float cannot hold exactly is rejected;
* sliding-window boundaries are the multiples of ``window_s`` counted from
  timestamp ``0``;
* a trace must be a non-empty sequence (not text, bytes, a set or a generator).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``remaining`` is the quota left after this request: tokens in the bucket,
    or the limit minus the weighted window count (never below zero).
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
    """Decisions for one trace, in trace order, with rejection statistics.

    ``rejection_rate`` is ``rejected / total``.  ``max_retry_after_s`` is the
    largest delay among rejected requests, or ``0.0`` if none was rejected.
    """

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


class _Limiter:
    """Shared timestamp validation and trace simulation."""

    def __init__(self) -> None:
        self._last: float | None = None

    def allow(self, timestamp: float) -> Decision:
        """Decide one request made at ``timestamp`` and update the limiter.

        Raises ``TypeError`` if ``timestamp`` is not an ``int`` or ``float`` and
        ``ValueError`` if it is not finite, is an ``int`` that a float cannot
        hold exactly, or is earlier than the previous request.  A rejected
        argument leaves the limiter unchanged.
        """
        now = _require_timestamp("timestamp", timestamp, self._last)
        return self._advance(now)

    def simulate(self, trace: Sequence[float]) -> SimulationResult:
        """Decide every request in ``trace``, a sequence of timestamps.

        The whole trace is validated first, so a bad trace leaves the limiter
        unchanged.  Statistics cover this call only; limiter state carries over.

        Raises ``TypeError`` if ``trace`` is not a sequence, is text or bytes,
        or holds a non-number, and ``ValueError`` if it is empty, decreases
        (also relative to earlier requests) or holds a value that is not
        finite or not exactly representable as a float.
        """
        if not isinstance(trace, Sequence) or isinstance(
            trace, (str, bytes, bytearray, memoryview)
        ):
            raise TypeError("trace must be a sequence of timestamps")
        if not trace:
            raise ValueError("trace must not be empty")
        times: list[float] = []
        previous = self._last
        for index, value in enumerate(trace):
            previous = _require_timestamp(f"trace[{index}]", value, previous)
            times.append(previous)

        decisions = tuple(self._advance(now) for now in times)
        denied = [d.retry_after_s for d in decisions if not d.allowed]
        return SimulationResult(
            decisions=decisions,
            total=len(decisions),
            allowed=len(decisions) - len(denied),
            rejected=len(denied),
            rejection_rate=len(denied) / len(decisions),
            max_retry_after_s=max(denied, default=0.0),
        )

    def _advance(self, now: float) -> Decision:
        allowed, target, remaining = self._decide(_exact(now))
        self._last = now
        if allowed:
            delay = 0.0
        elif target is None:
            delay = math.inf
        else:
            delay = _delay_until(now, target)
        return Decision(now, allowed, delay, float(remaining))

    def _decide(self, now: Fraction) -> tuple[bool, Fraction | None, Fraction]:
        """Return ``(allowed, retry time or None for never, remaining)``."""
        raise NotImplementedError


class TokenBucket(_Limiter):
    """Token bucket that starts full and refills continuously.

    A request is allowed when at least one token is available and consumes it.
    Rejected requests consume nothing.
    """

    def __init__(self, capacity: float, refill_rate_per_s: float) -> None:
        """Create a bucket of ``capacity`` tokens refilled at the given rate.

        Raises ``TypeError`` if an argument is not an ``int`` or ``float`` and
        ``ValueError`` if it is not positive, not finite or not exactly
        representable as a float.
        """
        super().__init__()
        self._capacity = _exact(_require_positive("capacity", capacity))
        self._rate = _exact(_require_positive("refill_rate_per_s", refill_rate_per_s))
        self._tokens = self._capacity
        self._updated: Fraction | None = None

    def _decide(self, now: Fraction) -> tuple[bool, Fraction | None, Fraction]:
        if self._updated is not None:
            refill = (now - self._updated) * self._rate
            self._tokens = min(self._capacity, self._tokens + refill)
        self._updated = now
        if self._tokens >= 1:
            self._tokens -= 1
            return True, None, self._tokens
        target = None
        if self._capacity >= 1:
            target = now + (1 - self._tokens) / self._rate
        return False, target, self._tokens


class SlidingWindowCounter(_Limiter):
    """Approximate sliding window built from two fixed-window counters.

    The weighted count is the current window's count plus the previous window's
    count scaled by the fraction of it still inside the sliding window.  A
    request is allowed when the weighted count plus one does not exceed
    ``limit``.  Rejected requests are not counted.
    """

    def __init__(self, limit: float, window_s: float) -> None:
        """Allow about ``limit`` requests per ``window_s`` seconds.

        Raises ``TypeError`` if an argument is not an ``int`` or ``float`` and
        ``ValueError`` if it is not positive, not finite or not exactly
        representable as a float.
        """
        super().__init__()
        self._limit = _exact(_require_positive("limit", limit))
        self._window = _exact(_require_positive("window_s", window_s))
        self._index: int | None = None
        self._current = 0
        self._previous = 0

    def _decide(self, now: Fraction) -> tuple[bool, Fraction | None, Fraction]:
        index = math.floor(now / self._window)
        if index != self._index:
            adjacent = self._index is not None and index == self._index + 1
            self._previous = self._current if adjacent else 0
            self._current = 0
            self._index = index
        start = index * self._window
        weight = 1 - (now - start) / self._window
        count = self._current + self._previous * weight
        if count + 1 <= self._limit:
            self._current += 1
            return True, None, self._limit - count - 1
        remaining = max(Fraction(0), self._limit - count)
        room = self._limit - 1
        if room < 0:
            return False, None, remaining
        if self._current <= room:
            # The previous window's weight decays enough within this window.
            share = (room - self._current) / self._previous
            return False, start + self._window * (1 - share), remaining
        # This window alone is too full: wait for it to decay in the next one.
        share = room / self._current
        return False, start + self._window * (2 - share), remaining


def _require_number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be an int or float")
    try:
        number = float(value)
    except OverflowError:
        raise ValueError(f"{name} is too large for a float") from None
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    if number != value:
        raise ValueError(f"{name} is not exactly representable as a float")
    return number


def _require_positive(name: str, value: object) -> float:
    number = _require_number(name, value)
    if number <= 0:
        raise ValueError(f"{name} must be positive")
    return number


def _require_timestamp(name: str, value: object, previous: float | None) -> float:
    number = _require_number(name, value)
    if previous is not None and number < previous:
        raise ValueError(f"{name} must not be earlier than the previous timestamp")
    return number


def _exact(number: float) -> Fraction:
    return Fraction(float.__repr__(number))


def _delay_until(now: float, target: Fraction) -> float:
    """Return a float delay such that ``now + delay`` reaches ``target``."""
    try:
        moment = float(target)
    except OverflowError:
        return math.inf
    while math.isfinite(moment) and _exact(moment) < target:
        moment = math.nextafter(moment, math.inf)
    delay = moment - now
    while now + delay < moment:
        delay = math.nextafter(delay, math.inf)
    return delay
