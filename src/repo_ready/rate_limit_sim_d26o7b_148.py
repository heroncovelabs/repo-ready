"""Deterministic rate-limit simulators: token bucket and sliding-window counter.

Both limiters are driven by explicit float timestamps (seconds); they never read
the wall clock.  Standard library only.

Arithmetic is exact.  Every float input (timestamp, rate, capacity, limit,
window) is interpreted through its shortest round-trip ``repr`` and then
converted to :class:`fractions.Fraction`, so ``0.3`` means exactly 3/10 and ten
refills of ``0.1`` at rate ``1.0`` yield exactly one token.

Retry-after is computed exactly, then rounded to a float that is guaranteed to
satisfy ``now + retry_after_s >= refill_point`` under float addition.  A client
that waits exactly ``retry_after_s`` is therefore admitted, and a denied request
is never told to wait ``0.0`` seconds.

Decisions:

* :class:`TokenBucket` holds up to ``capacity`` tokens, refilled continuously at
  ``rate`` tokens per second.  Each request costs one token.
* :class:`SlidingWindowCounter` keeps fixed windows of ``window_s`` seconds.  The
  estimate is ``previous * overlap + current``, where ``overlap`` is the share of
  the previous window that still lies within the trailing window.  A request is
  admitted while ``estimate + 1 <= limit``.

Invalid parameters and non-monotonic traces raise :class:`ValueError`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Iterable, Sequence, Union

__all__ = [
    "Decision",
    "RejectionStats",
    "SimulationResult",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate_trace",
]

Number = Union[int, float]


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request.

    ``retry_after_s`` is ``0.0`` when allowed.  ``remaining`` is the number of
    whole requests still admissible at ``timestamp`` after this decision (token
    bucket: tokens left; sliding window: ``limit - estimate``), never negative.
    """

    allowed: bool
    timestamp: float
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class RejectionStats:
    """Aggregate counts over a trace."""

    total: int
    allowed: int
    denied: int
    rejection_rate: float
    max_retry_after_s: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions plus aggregate rejection statistics."""

    decisions: tuple
    stats: RejectionStats


def _check_number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    as_float = float(value)
    if not math.isfinite(as_float):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return as_float


def _positive(name: str, value: object) -> Fraction:
    as_float = _check_number(name, value)
    if as_float <= 0.0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return Fraction(repr(as_float))


def _at_least_one(name: str, value: object) -> Fraction:
    exact = _positive(name, value)
    if exact < 1:
        raise ValueError(f"{name} must be at least 1, got {value!r}")
    return exact


def _timestamp(value: object) -> tuple[float, Fraction]:
    as_float = _check_number("timestamp", value)
    return as_float, Fraction(repr(as_float))


def _retry_after(now_float: float, now: Fraction, target: Fraction) -> float:
    """Smallest float ``r`` (near ``target - now``) with ``now_float + r >= target``.

    The check uses the same float addition a client would perform, so waiting
    exactly the returned value lands at or after the refill point.  The result is
    always strictly positive when ``target > now``.
    """
    if target <= now:
        raise ValueError("internal error: retry target must lie in the future")
    r = max(float(target - now), math.ulp(now_float))
    while Fraction(repr(now_float + r)) < target:
        # Step by at least one grid unit of the timestamp, otherwise a tiny
        # increment of ``r`` would not change ``now + r`` and the loop stalls.
        r += max(math.ulp(now_float), math.ulp(r))
    return r


class TokenBucket:
    """Token bucket starting full, refilled at ``rate`` tokens per second."""

    def __init__(self, rate: Number, capacity: Number) -> None:
        self._rate = _positive("rate", rate)
        self._capacity = _at_least_one("capacity", capacity)
        self._tokens: Fraction = self._capacity
        self._last: Fraction | None = None

    @property
    def tokens(self) -> float:
        """Tokens available as of the last processed timestamp."""
        return float(self._tokens)

    def try_acquire(self, timestamp: Number) -> Decision:
        """Attempt to admit one request arriving at ``timestamp``."""
        now_float, now = _timestamp(timestamp)
        if self._last is not None:
            if now < self._last:
                raise ValueError(
                    f"timestamps must be non-decreasing: {timestamp!r} < {float(self._last)!r}"
                )
            elapsed = now - self._last
            self._tokens = min(self._capacity, self._tokens + elapsed * self._rate)
        self._last = now

        if self._tokens >= 1:
            self._tokens -= 1
            return Decision(True, now_float, 0.0, float(self._tokens))

        target = now + (1 - self._tokens) / self._rate
        retry = _retry_after(now_float, now, target)
        return Decision(False, now_float, retry, 0.0)


class SlidingWindowCounter:
    """Sliding-window counter over fixed windows of ``window_s`` seconds."""

    def __init__(self, limit: Number, window_s: Number) -> None:
        self._limit = _at_least_one("limit", limit)
        self._window = _positive("window_s", window_s)
        self._index: int | None = None  # index of the current fixed window
        self._prev = 0  # admitted count in window ``_index - 1``
        self._cur = 0  # admitted count in window ``_index``
        self._last_seen: Fraction | None = None

    def _window_index(self, now: Fraction) -> int:
        return math.floor(now / self._window)

    def _roll(self, index: int) -> None:
        if self._index is None or index > self._index + 1:
            self._prev = 0
            self._cur = 0
        elif index == self._index + 1:
            self._prev = self._cur
            self._cur = 0
        self._index = index

    def _estimate(self, now: Fraction) -> Fraction:
        assert self._index is not None
        start = self._index * self._window
        overlap = 1 - (now - start) / self._window
        return self._prev * overlap + self._cur

    def try_acquire(self, timestamp: Number) -> Decision:
        """Attempt to admit one request arriving at ``timestamp``."""
        now_float, now = _timestamp(timestamp)
        if self._last_seen is not None and now < self._last_seen:
            raise ValueError(f"timestamps must be non-decreasing: {timestamp!r}")
        self._roll(self._window_index(now))
        self._last_seen = now

        estimate = self._estimate(now)
        if estimate + 1 <= self._limit:
            self._cur += 1
            remaining = float(self._limit - (estimate + 1))
            return Decision(True, now_float, 0.0, max(0.0, remaining))

        target = self._next_admissible(now)
        retry = _retry_after(now_float, now, target)
        return Decision(False, now_float, retry, 0.0)

    def _next_admissible(self, now: Fraction) -> Fraction:
        """Earliest instant >= ``now`` at which a request would be admitted.

        Assumes no further admissions happen in between, which is the case
        for the retry-after computation.
        """
        assert self._index is not None
        k = self._index
        # (window index, previous count, current count) for the next windows.
        candidates = (
            (k, self._prev, self._cur),
            (k + 1, self._cur, 0),
            (k + 2, 0, 0),
        )
        for index, prev, cur in candidates:
            if prev == 0:
                if cur + 1 <= self._limit:
                    fraction = Fraction(0)
                else:
                    continue
            else:
                fraction = 1 - (self._limit - 1 - cur) / prev
                if fraction < 0:
                    fraction = Fraction(0)
                if fraction >= 1:
                    continue
            when = (index + fraction) * self._window
            if when >= now:
                return when
        raise ValueError("internal error: no admissible instant found")


def simulate_trace(limiter: Union[TokenBucket, SlidingWindowCounter],
                   timestamps: Iterable[Number]) -> SimulationResult:
    """Run ``limiter`` over a trace of request timestamps.

    The whole trace is validated (finite, real, non-decreasing) before any
    request is processed, so an invalid trace raises :class:`ValueError` without
    partially mutating the limiter.
    """
    stamps: Sequence[Number] = tuple(timestamps)
    previous: Fraction | None = None
    for stamp in stamps:
        _, exact = _timestamp(stamp)
        if previous is not None and exact < previous:
            raise ValueError(f"trace timestamps must be non-decreasing: {stamp!r}")
        previous = exact

    decisions = tuple(limiter.try_acquire(stamp) for stamp in stamps)
    total = len(decisions)
    allowed = sum(1 for d in decisions if d.allowed)
    denied = total - allowed
    stats = RejectionStats(
        total=total,
        allowed=allowed,
        denied=denied,
        rejection_rate=(denied / total) if total else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
    return SimulationResult(decisions=decisions, stats=stats)
