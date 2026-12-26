"""Deterministic token-bucket and sliding-window-counter rate-limit simulators.

Time is supplied by the caller as timestamps in seconds; no clock is read.
Timestamps of successive requests must be non-decreasing (equal timestamps
model a burst).  Negative timestamps are valid.

Each number is read as the shortest decimal that round-trips to its ``float``
(``0.1`` means exactly one tenth) and all accounting uses exact rational
arithmetic, so refills never drift.  For a denied request, ``retry_after_s`` is
rounded up so that a request at ``timestamp + retry_after_s`` is admitted if no
other request is admitted first.  It is ``0.0`` for admitted requests and
``math.inf`` when the wait is too large for a ``float``.

Deliberate limits: every request costs exactly one unit; capacities and window
limits are whole numbers from 1 to ``MAX_CAPACITY``; rates, window lengths and
timestamps must be finite ``int`` or ``float`` values (not ``bool``), and an
``int`` must be exactly representable as a ``float``.

The sliding window counter uses fixed windows aligned to multiples of
``window_s`` from timestamp zero.  It estimates usage as the current window's
count plus the previous window's count weighted by the fraction of the previous
window still inside the sliding window.  It is an approximation of a sliding
log, not an exact one.  Denied requests consume nothing in either limiter.

Wrong argument types raise ``TypeError``; invalid values raise ``ValueError``.
A call that raises leaves the limiter unchanged.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

#: Largest accepted token-bucket capacity or sliding-window limit.
MAX_CAPACITY = 1_000_000_000


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``remaining`` is the number of further requests that would be admitted at
    the same ``timestamp``.
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: int


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions and aggregate rejection statistics for a trace.

    ``rejection_rate`` is ``rejected / total`` and ``max_retry_after_s`` is
    ``0.0`` when nothing was rejected.
    """

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


class TokenBucket:
    """Token bucket that starts full and refills continuously."""

    def __init__(self, capacity: int, refill_rate: float) -> None:
        """Create a bucket of ``capacity`` tokens refilled at ``refill_rate`` per second.

        Raises ``TypeError`` for a non-``int`` capacity or non-numeric rate and
        ``ValueError`` for a capacity outside ``1..MAX_CAPACITY`` or a rate
        that is not finite and positive.
        """
        self._capacity = _require_capacity("capacity", capacity)
        self._refill_rate = _require_positive("refill_rate", refill_rate)
        self._rate = _exact(self._refill_rate)
        self._tokens = Fraction(self._capacity)
        self._last: float | None = None

    @property
    def capacity(self) -> int:
        """Return the maximum number of tokens."""
        return self._capacity

    @property
    def refill_rate(self) -> float:
        """Return the refill rate in tokens per second."""
        return self._refill_rate

    @property
    def last_timestamp(self) -> float | None:
        """Return the latest request timestamp, or ``None`` before any request."""
        return self._last

    def request(self, timestamp: float) -> Decision:
        """Decide one request arriving at ``timestamp``.

        Raises ``TypeError`` if ``timestamp`` is not a number and ``ValueError``
        if it is not finite or precedes the previous request.
        """
        now = _require_timestamp("timestamp", timestamp, self._last)
        exact_now = _exact(now)
        tokens = self._tokens
        if self._last is not None:
            refill = (exact_now - _exact(self._last)) * self._rate
            tokens = min(Fraction(self._capacity), tokens + refill)

        allowed = tokens >= 1
        retry_after = 0.0
        if allowed:
            tokens -= 1
        else:
            retry_after = _retry_after(now, exact_now + (1 - tokens) / self._rate)

        self._tokens = tokens
        self._last = now
        return Decision(now, allowed, retry_after, math.floor(tokens))


class SlidingWindowCounter:
    """Sliding-window-counter limiter over two adjacent fixed windows."""

    def __init__(self, limit: int, window_s: float) -> None:
        """Admit about ``limit`` requests per sliding ``window_s`` seconds.

        Raises ``TypeError`` for a non-``int`` limit or non-numeric window and
        ``ValueError`` for a limit outside ``1..MAX_CAPACITY`` or a window
        that is not finite and positive.
        """
        self._limit = _require_capacity("limit", limit)
        self._window_s = _require_positive("window_s", window_s)
        self._window = _exact(self._window_s)
        self._index = 0
        self._current = 0
        self._previous = 0
        self._last: float | None = None

    @property
    def limit(self) -> int:
        """Return the request quota per window."""
        return self._limit

    @property
    def window_s(self) -> float:
        """Return the window length in seconds."""
        return self._window_s

    @property
    def last_timestamp(self) -> float | None:
        """Return the latest request timestamp, or ``None`` before any request."""
        return self._last

    def request(self, timestamp: float) -> Decision:
        """Decide one request arriving at ``timestamp``.

        Raises ``TypeError`` if ``timestamp`` is not a number and ``ValueError``
        if it is not finite or precedes the previous request.
        """
        now = _require_timestamp("timestamp", timestamp, self._last)
        exact_now = _exact(now)
        index = exact_now // self._window
        current, previous = self._current, self._previous
        if index != self._index:
            previous = current if index == self._index + 1 else 0
            current = 0

        start = index * self._window
        weight = 1 - (exact_now - start) / self._window
        estimate = previous * weight + current

        allowed = estimate + 1 <= self._limit
        retry_after = 0.0
        if allowed:
            current += 1
            estimate += 1
        else:
            retry_after = _retry_after(now, self._ready_at(start, current, previous))

        self._index, self._current, self._previous = index, current, previous
        self._last = now
        return Decision(now, allowed, retry_after, math.floor(self._limit - estimate))

    def _ready_at(self, start: Fraction, current: int, previous: int) -> Fraction:
        """Return the earliest time a currently denied request would be admitted."""
        spare = self._limit - 1 - current
        if spare >= 0:
            # A denial with spare room implies previous > 0.
            return start + self._window * (1 - Fraction(spare, previous))
        # The current window is full: wait for part of it to slide out.
        return start + self._window + self._window / self._limit


def simulate(
    limiter: TokenBucket | SlidingWindowCounter,
    timestamps: Sequence[float],
) -> SimulationResult:
    """Run a request trace through ``limiter``, updating its state.

    ``timestamps`` must be a non-empty sequence (not text or bytes) in
    non-decreasing order, not earlier than the limiter's last request.  The
    whole trace is validated before any request is processed.

    Raises ``TypeError`` for a wrong limiter, container or element type and
    ``ValueError`` for an empty, non-finite or out-of-order trace.
    """
    if not isinstance(limiter, (TokenBucket, SlidingWindowCounter)):
        raise TypeError("limiter must be a TokenBucket or SlidingWindowCounter")
    text_types = (str, bytes, bytearray, memoryview)
    if isinstance(timestamps, text_types) or not isinstance(timestamps, Sequence):
        raise TypeError("timestamps must be a sequence of numbers")

    trace: list[float] = []
    last = limiter.last_timestamp
    for position, value in enumerate(timestamps):
        last = _require_timestamp(f"timestamps[{position}]", value, last)
        trace.append(last)
    if not trace:
        raise ValueError("timestamps must not be empty")

    decisions = tuple(limiter.request(value) for value in trace)
    rejected = sum(not decision.allowed for decision in decisions)
    return SimulationResult(
        decisions=decisions,
        total=len(decisions),
        allowed=len(decisions) - rejected,
        rejected=rejected,
        rejection_rate=rejected / len(decisions),
        max_retry_after_s=max(decision.retry_after_s for decision in decisions),
    )


def _require_finite(name: str, value: object) -> float:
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
    number = _require_finite(name, value)
    if number <= 0:
        raise ValueError(f"{name} must be positive")
    return number


def _require_capacity(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int")
    if not 1 <= value <= MAX_CAPACITY:
        raise ValueError(f"{name} must be between 1 and {MAX_CAPACITY}")
    return value


def _require_timestamp(name: str, value: object, last: float | None) -> float:
    number = _require_finite(name, value)
    if last is not None and number < last:
        raise ValueError(f"{name} must not precede the previous timestamp")
    return number


def _exact(number: float) -> Fraction:
    return Fraction(repr(float(number)))


def _retry_after(now: float, ready: Fraction) -> float:
    """Return a float delay whose addition to ``now`` reaches ``ready``."""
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
