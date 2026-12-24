"""Deterministic rate-limit simulators for API quotas.

:class:`TokenBucket` and :class:`SlidingWindowCounter` decide requests at
explicit timestamps (seconds); no wall clock is read.  ``allow`` decides one
request and updates the limiter; ``simulate`` replays a whole trace on a fresh
copy of the limiter and returns a :class:`SimulationReport`.

Arithmetic is exact: each number is read as the shortest decimal that
round-trips to its float (``0.1`` means one tenth), so ``0.3 - 0.2`` refills
exactly as much as ``0.1``.  A ``retry_after_s`` is never below the exact wait;
it is rounded up to a float when needed.  Adding it to a large timestamp is
ordinary float addition and can round.

The sliding-window counter is the usual two-window approximation.  Windows are
aligned to multiples of ``window_s`` from time zero, and the usage estimate is
``previous * (1 - elapsed / window_s) + current``.  Rejected requests consume
nothing in either limiter.

Deliberate limits:

* every request costs exactly one token;
* ``capacity`` and ``limit`` are integers from 1 to :data:`MAX_CAPACITY`;
* ``refill_rate`` (tokens per second) lies in [:data:`MIN_RATE`,
  :data:`MAX_RATE`];
* ``window_s`` lies in [:data:`MIN_WINDOW_S`, :data:`MAX_WINDOW_S`];
* timestamps are ``int`` or ``float`` (negative allowed) with a magnitude of
  at most :data:`MAX_TIMESTAMP`, and must never decrease.

Wrong types (including ``bool``) raise ``TypeError``; non-finite,
out-of-range, empty or non-monotonic values raise ``ValueError``.
:class:`Decision` and :class:`SimulationReport` are output records built by
this module and are not validated.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Set
from dataclasses import asdict, dataclass
from fractions import Fraction

MAX_CAPACITY = 1_000_000_000
MIN_RATE = 1e-9
MAX_RATE = 1e9
MIN_WINDOW_S = 1e-9
MAX_WINDOW_S = 1e9
MAX_TIMESTAMP = 1e12


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``retry_after_s`` is 0.0 when allowed; otherwise it is the wait until one
    request would be admitted if no other request arrived first.  ``remaining``
    is the (possibly fractional) number of tokens left after this decision.
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationReport:
    """Per-request decisions of a trace and its rejection statistics."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    first_rejected_index: int | None
    longest_rejection_streak: int
    max_retry_after_s: float

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["decisions"] = [asdict(decision) for decision in self.decisions]
        return data


class _Limiter:
    """Timestamp validation and trace replay shared by both limiters."""

    def __init__(self) -> None:
        self._last: float | None = None

    def allow(self, timestamp: float) -> Decision:
        """Decide one request arriving at ``timestamp``.

        Raises ``TypeError`` for a non-number and ``ValueError`` for a
        non-finite or out-of-range value, or one earlier than the previous
        request.  A rejected argument leaves the limiter unchanged.
        """
        now = _number(timestamp, "timestamp", -MAX_TIMESTAMP, MAX_TIMESTAMP)
        if self._last is not None and now < self._last:
            raise ValueError(f"timestamp {now!r} is earlier than {self._last!r}")
        self._last = now
        allowed, wait, remaining = self._decide(_exact(now))
        return Decision(now, allowed, _round_up(wait), float(remaining))

    def simulate(self, timestamps: Iterable[float]) -> SimulationReport:
        """Replay ``timestamps`` on a fresh limiter with the same settings.

        This limiter's own state is neither used nor changed.  The whole trace
        is validated before any request is decided.  Raises ``TypeError`` if
        ``timestamps`` is not an ordered iterable of numbers (strings, bytes,
        mappings and sets are refused) and ``ValueError`` if it is empty, holds
        a non-finite or out-of-range value, or decreases.
        """
        trace = _trace(timestamps)
        limiter = self._fresh()
        decisions = tuple(limiter.allow(now) for now in trace)
        first_rejected: int | None = None
        rejected = streak = longest = 0
        for index, decision in enumerate(decisions):
            if decision.allowed:
                streak = 0
                continue
            if first_rejected is None:
                first_rejected = index
            rejected += 1
            streak += 1
            longest = max(longest, streak)
        return SimulationReport(
            decisions=decisions,
            total=len(decisions),
            allowed=len(decisions) - rejected,
            rejected=rejected,
            rejection_rate=rejected / len(decisions),
            first_rejected_index=first_rejected,
            longest_rejection_streak=longest,
            max_retry_after_s=max(d.retry_after_s for d in decisions),
        )

    def _fresh(self) -> _Limiter:
        raise NotImplementedError

    def _decide(self, now: Fraction) -> tuple[bool, Fraction, Fraction]:
        """Return ``(allowed, exact_wait, remaining)`` and update state."""
        raise NotImplementedError


class TokenBucket(_Limiter):
    """Bucket that starts full and refills continuously up to ``capacity``."""

    def __init__(self, capacity: int, refill_rate: float) -> None:
        """Create a bucket holding ``capacity`` tokens, refilled per second.

        Raises ``TypeError`` for a non-integer ``capacity`` or non-numeric
        ``refill_rate`` and ``ValueError`` for either being out of range.
        """
        super().__init__()
        self._capacity = _count(capacity, "capacity")
        self._rate = _number(refill_rate, "refill_rate", MIN_RATE, MAX_RATE)
        self._tokens = Fraction(self._capacity)
        self._updated: Fraction | None = None

    def _fresh(self) -> TokenBucket:
        return TokenBucket(self._capacity, self._rate)

    def _decide(self, now: Fraction) -> tuple[bool, Fraction, Fraction]:
        rate = _exact(self._rate)
        if self._updated is not None:
            refilled = self._tokens + (now - self._updated) * rate
            self._tokens = min(Fraction(self._capacity), refilled)
        self._updated = now
        if self._tokens >= 1:
            self._tokens -= 1
            return True, Fraction(0), self._tokens
        return False, (1 - self._tokens) / rate, self._tokens


class SlidingWindowCounter(_Limiter):
    """Admit about ``limit`` requests per sliding ``window_s`` seconds."""

    def __init__(self, limit: int, window_s: float) -> None:
        """Create a counter for ``limit`` requests per ``window_s`` seconds.

        Raises ``TypeError`` for a non-integer ``limit`` or non-numeric
        ``window_s`` and ``ValueError`` for either being out of range.
        """
        super().__init__()
        self._limit = _count(limit, "limit")
        self._window = _number(window_s, "window_s", MIN_WINDOW_S, MAX_WINDOW_S)
        self._index: int | None = None
        self._previous = 0
        self._current = 0

    def _fresh(self) -> SlidingWindowCounter:
        return SlidingWindowCounter(self._limit, self._window)

    def _decide(self, now: Fraction) -> tuple[bool, Fraction, Fraction]:
        window = _exact(self._window)
        index = math.floor(now / window)
        if index != self._index:
            adjacent = self._index is not None and index == self._index + 1
            self._previous = self._current if adjacent else 0
            self._current = 0
            self._index = index
        start = index * window
        used = self._previous * (1 - (now - start) / window) + self._current
        if used + 1 <= self._limit:
            self._current += 1
            return True, Fraction(0), self._limit - used - 1
        spare = self._limit - 1 - self._current
        if spare >= 0:
            # The previous window's weight decays enough within this window.
            retry_at = start + window * (1 - Fraction(spare, self._previous))
        else:
            # This window is full: its count must decay during the next one.
            retry_at = start + window * (2 - Fraction(self._limit - 1, self._current))
        return False, retry_at - now, self._limit - used


def _count(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if not 1 <= value <= MAX_CAPACITY:
        raise ValueError(f"{name} must be between 1 and {MAX_CAPACITY}")
    return int(value)


def _number(value: object, name: str, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    # NaN and infinities fail this comparison, as do integers too big for float.
    if not low <= value <= high:
        raise ValueError(f"{name} must be a finite number between {low} and {high}")
    return float(value)


def _trace(timestamps: object) -> list[float]:
    unordered = (str, bytes, bytearray, Mapping, Set)
    if isinstance(timestamps, unordered) or not isinstance(timestamps, Iterable):
        raise TypeError("timestamps must be an ordered iterable of numbers")
    trace: list[float] = []
    for index, value in enumerate(timestamps):
        now = _number(value, f"timestamps[{index}]", -MAX_TIMESTAMP, MAX_TIMESTAMP)
        if trace and now < trace[-1]:
            raise ValueError(f"timestamps[{index}] is earlier than the one before it")
        trace.append(now)
    if not trace:
        raise ValueError("timestamps must not be empty")
    return trace


def _exact(value: float) -> Fraction:
    return Fraction(repr(value))


def _round_up(value: Fraction) -> float:
    result = float(value)
    while _exact(result) < value:
        result = math.nextafter(result, math.inf)
    return result
