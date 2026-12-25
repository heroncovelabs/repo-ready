"""Simulate API rate limits deterministically against explicit timestamps.

Two limiters share one interface, ``check(timestamp, cost=1.0)``:

* :class:`TokenBucket` starts full, refills continuously at ``rate`` tokens per
  second up to ``capacity``, and admits a request while enough tokens remain.
* :class:`SlidingWindowCounter` counts admitted cost in fixed windows aligned
  to multiples of ``window_s``.  Its usage estimate is the current window's
  count plus the previous window's count weighted by how much of that window
  the sliding window still overlaps.

:func:`simulate_trace` replays a whole request trace and adds rejection stats.

The wall clock is never read.  Inputs are taken at their decimal value (``0.1``
means one tenth) and state is kept as exact fractions, so refills do not drift
no matter how many requests are replayed.  Every invalid input raises
``ValueError`` and leaves the limiter unchanged.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class Request:
    """One trace entry: when the request arrives and how much quota it costs."""

    timestamp: float
    cost: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "timestamp", _finite(self.timestamp, "timestamp"))
        object.__setattr__(self, "cost", _positive(self.cost, "cost"))


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``remaining`` is the quota left after the decision.  ``retry_after_s`` is
    0.0 when allowed; otherwise it is the wait after which the same request
    would be admitted if nothing else arrived (``math.inf`` if that moment is
    beyond the range of a float).
    """

    timestamp: float
    cost: float
    allowed: bool
    remaining: float
    retry_after_s: float

    def to_dict(self) -> dict[str, object]:
        return {
            "timestamp": self.timestamp,
            "cost": self.cost,
            "allowed": self.allowed,
            "remaining": self.remaining,
            "retry_after_s": self.retry_after_s,
        }


@dataclass(frozen=True)
class SimulationReport:
    """Per-request decisions, in trace order, and aggregate rejection stats."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float
    longest_rejection_streak: int

    def to_dict(self) -> dict[str, object]:
        return {
            "decisions": [decision.to_dict() for decision in self.decisions],
            "total": self.total,
            "allowed": self.allowed,
            "rejected": self.rejected,
            "rejection_rate": self.rejection_rate,
            "max_retry_after_s": self.max_retry_after_s,
            "longest_rejection_streak": self.longest_rejection_streak,
        }


class _Limiter:
    """Shared request validation and monotonic clock."""

    def __init__(self, quota: float) -> None:
        self._quota = _exact(quota)
        self._last: float | None = None

    def check(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Decide one request, consuming quota only if it is allowed.

        Raises ``ValueError`` for a non-finite or decreasing ``timestamp``, a
        non-positive ``cost``, or a ``cost`` above the limiter's total quota,
        which could never be admitted.
        """
        request = Request(timestamp, cost)
        if self._last is not None and request.timestamp < self._last:
            raise ValueError(
                f"timestamps must be non-decreasing: {request.timestamp} follows {self._last}"
            )
        exact_cost = _exact(request.cost)
        if exact_cost > self._quota:
            raise ValueError(
                f"cost {request.cost} exceeds the total quota of {float(self._quota)}"
            )
        now = _exact(request.timestamp)
        self._advance(now)
        self._last = request.timestamp
        allowed = exact_cost <= self._available(now)
        if allowed:
            self._consume(exact_cost)
            retry_after_s = 0.0
        else:
            retry_after_s = _wait_until(request.timestamp, self._ready_at(now, exact_cost))
        return Decision(
            timestamp=request.timestamp,
            cost=request.cost,
            allowed=allowed,
            remaining=float(self._available(now)),
            retry_after_s=retry_after_s,
        )

    def _advance(self, now: Fraction) -> None:
        raise NotImplementedError

    def _available(self, now: Fraction) -> Fraction:
        raise NotImplementedError

    def _consume(self, cost: Fraction) -> None:
        raise NotImplementedError

    def _ready_at(self, now: Fraction, cost: Fraction) -> Fraction:
        raise NotImplementedError


class TokenBucket(_Limiter):
    """Token bucket refilled at ``rate`` tokens per second up to ``capacity``."""

    def __init__(self, rate: float, capacity: float) -> None:
        self.rate = _positive(rate, "rate")
        self.capacity = _positive(capacity, "capacity")
        super().__init__(self.capacity)
        self._rate = _exact(self.rate)
        self._tokens = self._quota
        self._refilled_at: Fraction | None = None

    def _advance(self, now: Fraction) -> None:
        if self._refilled_at is not None:
            refill = (now - self._refilled_at) * self._rate
            self._tokens = min(self._quota, self._tokens + refill)
        self._refilled_at = now

    def _available(self, now: Fraction) -> Fraction:
        return self._tokens

    def _consume(self, cost: Fraction) -> None:
        self._tokens -= cost

    def _ready_at(self, now: Fraction, cost: Fraction) -> Fraction:
        return now + (cost - self._tokens) / self._rate


class SlidingWindowCounter(_Limiter):
    """Sliding-window counter admitting about ``limit`` cost per ``window_s``."""

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _positive(limit, "limit")
        self.window_s = _positive(window_s, "window_s")
        super().__init__(self.limit)
        self._window = _exact(self.window_s)
        self._index: int | None = None
        self._previous = Fraction(0)
        self._current = Fraction(0)

    def _advance(self, now: Fraction) -> None:
        index = now // self._window
        if self._index is not None and index != self._index:
            adjacent = index == self._index + 1
            self._previous = self._current if adjacent else Fraction(0)
            self._current = Fraction(0)
        self._index = index

    def _available(self, now: Fraction) -> Fraction:
        elapsed = (now % self._window) / self._window
        return self._quota - self._current - self._previous * (1 - elapsed)

    def _consume(self, cost: Fraction) -> None:
        self._current += cost

    def _ready_at(self, now: Fraction, cost: Fraction) -> Fraction:
        # Usage never rises without new requests, so the first moment the
        # decaying window's weighted count fits is the answer.
        start = (now // self._window) * self._window
        room = self._quota - cost - self._current
        decaying = self._previous
        if room < 0:
            # The current window alone is too full: wait until it becomes the
            # previous window and decays far enough.
            start += self._window
            room = self._quota - cost
            decaying = self._current
        return start + (1 - room / decaying) * self._window


def simulate_trace(
    limiter: TokenBucket | SlidingWindowCounter, trace: Iterable[Request | float]
) -> SimulationReport:
    """Replay ``trace`` from the limiter's current state.

    Entries are :class:`Request` objects or bare timestamps with a cost of 1.
    Equal timestamps model a burst.  The replay uses a copy, so ``limiter``
    itself is unchanged and repeated simulations give identical reports.

    Raises ``ValueError`` if any entry is invalid or timestamps decrease; no
    partial report is returned.
    """
    if not isinstance(limiter, _Limiter):
        raise ValueError("limiter must be a TokenBucket or SlidingWindowCounter")
    if isinstance(trace, (str, bytes, bytearray)) or not isinstance(trace, Iterable):
        raise ValueError("trace must be an iterable of requests or timestamps")
    # All limiter attributes are immutable values, so a shallow copy isolates it.
    replay = copy.copy(limiter)
    decisions: list[Decision] = []
    streak = longest_streak = 0
    for entry in trace:
        request = entry if isinstance(entry, Request) else Request(entry)
        decision = replay.check(request.timestamp, request.cost)
        decisions.append(decision)
        streak = 0 if decision.allowed else streak + 1
        longest_streak = max(longest_streak, streak)
    total = len(decisions)
    rejected = sum(not decision.allowed for decision in decisions)
    return SimulationReport(
        decisions=tuple(decisions),
        total=total,
        allowed=total - rejected,
        rejected=rejected,
        rejection_rate=rejected / total if total else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
        longest_rejection_streak=longest_streak,
    )


def _wait_until(now: float, ready: Fraction) -> float:
    """Return a wait such that the float sum ``now + wait`` is not before ``ready``."""
    try:
        wait = float(ready - _exact(now))
        retry_at = now + wait
        if math.isinf(retry_at) or _exact(retry_at) >= ready:
            return wait
        # Rounding landed just short: aim for the first float at or after ready.
        retry_at = float(ready)
        if _exact(retry_at) < ready:
            retry_at = math.nextafter(retry_at, math.inf)
        gap = Fraction(retry_at) - Fraction(now)
        wait = float(gap)
        return wait if Fraction(wait) >= gap else math.nextafter(wait, math.inf)
    except OverflowError:
        return math.inf


def _exact(value: float) -> Fraction:
    return Fraction(repr(value))


def _finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    try:
        # float.__repr__ of a plain float is what _exact parses.
        number = float(value)
    except OverflowError:
        raise ValueError(f"{name} must be finite") from None
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _positive(value: object, name: str) -> float:
    number = _finite(value, name)
    if number <= 0:
        raise ValueError(f"{name} must be positive")
    return number
