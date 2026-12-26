"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided:

* :class:`TokenBucket` - tokens refill continuously at ``rate`` per second up
  to ``capacity``; each admitted request consumes one token.
* :class:`SlidingWindowCounter` - two fixed windows of ``window_s`` seconds.
  A request is admitted when ``previous * overlap + current + 1 <= limit``,
  where ``previous`` and ``current`` are the admitted counts of the previous
  and current windows and ``overlap`` is the share of the previous window that
  still overlaps the sliding interval ending now.

Time is always supplied explicitly as a float timestamp in seconds; nothing
reads the wall clock.  Internally all arithmetic is exact (``fractions.Fraction``
over the exact binary value of each float), so refills do not drift and a
request that returns after exactly ``retry_after_s`` is admitted, including at
rates such as 0.3 or 1.1 and at large timestamps.  Invalid parameters and
non-monotonic timestamps raise :class:`ValueError` before any state changes.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction
from typing import Union

Number = Union[int, float]

__all__ = [
    "Decision",
    "SimulationResult",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate",
]


def _finite(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} is out of range") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _positive(name: str, value: object) -> float:
    number = _finite(name, value)
    if number <= 0.0:
        raise ValueError(f"{name} must be positive")
    return number


def _timestamp(value: object) -> float:
    return _finite("timestamp", value)


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``retry_after_s`` is ``0.0`` when allowed.  When denied it is a positive
    number of seconds such that a request at ``timestamp + retry_after_s`` is
    admitted.  ``remaining`` is the quota left after the decision: tokens for
    :class:`TokenBucket`, and ``limit - estimated_count`` (floored at 0) for
    :class:`SlidingWindowCounter`.
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


class _Limiter:
    """Shared retry-time search over float timestamps."""

    def _would_admit(self, timestamp: float) -> bool:  # pragma: no cover
        raise NotImplementedError

    def _retry_after(self, now: float, hint: Fraction) -> float:
        """Return the smallest retry found near ``hint`` that is admitted.

        ``hint`` is the exact admission instant; float rounding of
        ``now + retry`` is absorbed by stepping the candidate timestamp by one
        ulp until a request at ``now + retry`` is admitted.  Only admission
        checks are trusted, so the returned value is always admissible.
        """
        target = max(float(hint), now)
        for _ in range(64):
            candidate = target - now
            if candidate > 0.0 and self._would_admit(now + candidate):
                return candidate
            target = math.nextafter(target, math.inf)
        raise RuntimeError("could not compute an admissible retry time")  # pragma: no cover


class TokenBucket(_Limiter):
    """Token bucket refilled continuously at ``rate`` tokens per second.

    The bucket starts with ``initial_tokens`` (default: full) at ``start``.
    ``capacity`` must be at least 1 because every request costs one token.
    """

    def __init__(
        self,
        rate: Number,
        capacity: Number,
        *,
        start: Number = 0.0,
        initial_tokens: Number | None = None,
    ) -> None:
        self._rate = Fraction(_positive("rate", rate))
        cap = _positive("capacity", capacity)
        if cap < 1.0:
            raise ValueError("capacity must be at least 1 token")
        self._capacity = Fraction(cap)
        start_f = _timestamp(start)
        self._last = Fraction(start_f)
        if initial_tokens is None:
            tokens = self._capacity
        else:
            tokens = Fraction(_finite("initial_tokens", initial_tokens))
            if tokens < 0 or tokens > self._capacity:
                raise ValueError("initial_tokens must be within [0, capacity]")
        self._tokens = tokens

    @property
    def rate(self) -> float:
        return float(self._rate)

    @property
    def capacity(self) -> float:
        return float(self._capacity)

    def _tokens_at(self, timestamp: Fraction) -> Fraction:
        refilled = self._tokens + (timestamp - self._last) * self._rate
        return min(self._capacity, refilled)

    def _would_admit(self, timestamp: float) -> bool:
        return self._tokens_at(Fraction(timestamp)) >= 1

    def allow(self, timestamp: Number) -> Decision:
        """Decide one request at ``timestamp`` and update the bucket."""
        now = _timestamp(timestamp)
        exact = Fraction(now)
        if exact < self._last:
            raise ValueError("timestamps must be non-decreasing")
        self._tokens = self._tokens_at(exact)
        self._last = exact
        if self._tokens >= 1:
            self._tokens -= 1
            return Decision(now, True, 0.0, float(self._tokens))
        hint = exact + (1 - self._tokens) / self._rate
        retry = self._retry_after(now, hint)
        return Decision(now, False, retry, float(self._tokens))


class SlidingWindowCounter(_Limiter):
    """Sliding-window counter built from two fixed windows.

    At most ``limit`` requests are admitted in any sliding ``window_s``
    interval, as estimated by weighting the previous window's admitted count by
    the fraction that still overlaps.
    """

    def __init__(self, limit: int, window_s: Number, *, start: Number = 0.0) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError("limit must be an integer")
        if limit < 1:
            raise ValueError("limit must be positive")
        self._limit = limit
        self._window = Fraction(_positive("window_s", window_s))
        start_f = _timestamp(start)
        self._last = Fraction(start_f)
        self._index = math.floor(self._last / self._window)
        self._current = 0
        self._previous = 0

    @property
    def limit(self) -> int:
        return self._limit

    @property
    def window_s(self) -> float:
        return float(self._window)

    def _rolled(self, timestamp: Fraction) -> tuple[int, int, int]:
        """Return (window index, current count, previous count) at ``timestamp``."""
        index = math.floor(timestamp / self._window)
        if index == self._index:
            return index, self._current, self._previous
        if index == self._index + 1:
            return index, 0, self._current
        return index, 0, 0

    def _estimate(self, timestamp: Fraction, index: int, current: int, previous: int) -> Fraction:
        share = (timestamp - index * self._window) / self._window
        return previous * (1 - share) + current

    def _would_admit(self, timestamp: float) -> bool:
        exact = Fraction(timestamp)
        index, current, previous = self._rolled(exact)
        estimate = self._estimate(exact, index, current, previous)
        return estimate + 1 <= self._limit

    def allow(self, timestamp: Number) -> Decision:
        """Decide one request at ``timestamp`` and update the counters."""
        now = _timestamp(timestamp)
        exact = Fraction(now)
        if exact < self._last:
            raise ValueError("timestamps must be non-decreasing")
        index, current, previous = self._rolled(exact)
        self._index, self._current, self._previous = index, current, previous
        self._last = exact
        estimate = self._estimate(exact, index, current, previous)
        if estimate + 1 <= self._limit:
            self._current += 1
            estimate += 1
            return Decision(now, True, 0.0, float(max(0, self._limit - estimate)))
        hint = self._retry_hint(exact, index, current, previous)
        retry = self._retry_after(now, hint)
        return Decision(now, False, retry, float(max(0, self._limit - estimate)))

    def _retry_hint(self, exact: Fraction, index: int, current: int, previous: int) -> Fraction:
        """Exact earliest instant at which the estimate allows one more request."""
        slack = self._limit - 1
        if current <= slack:
            # previous * (1 - share) + current <= slack, with previous > 0.
            share = 1 - Fraction(slack - current, previous)
            return (index + share) * self._window
        # Current count alone exceeds the slack: wait for it to become the
        # previous window and decay.
        share = 1 - Fraction(slack, current)
        return (index + 1 + share) * self._window


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions plus aggregate rejection statistics."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float


def simulate(limiter: _Limiter, timestamps: Iterable[Number]) -> SimulationResult:
    """Run a request trace through ``limiter``.

    The whole trace is validated first (finite, non-decreasing timestamps), so
    an invalid trace raises :class:`ValueError` without touching the limiter.
    """
    trace = [_timestamp(t) for t in timestamps]
    for earlier, later in zip(trace, trace[1:]):
        if later < earlier:
            raise ValueError("trace timestamps must be non-decreasing")
    decisions = tuple(limiter.allow(t) for t in trace)
    allowed = sum(1 for d in decisions if d.allowed)
    total = len(decisions)
    rejected = total - allowed
    rate = rejected / total if total else 0.0
    return SimulationResult(decisions, total, allowed, rejected, rate)
