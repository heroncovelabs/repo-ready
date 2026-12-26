"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven by explicit float timestamps in seconds
(no wall-clock access) and implemented with the standard library only:

* ``TokenBucket(rate_per_s, capacity, start_s=0.0)`` starts full and refills
  continuously at ``rate_per_s`` tokens per second up to ``capacity``.
* ``SlidingWindowCounter(limit, window_s, start_s=0.0)`` keeps two fixed
  windows.  The estimate at time ``t`` is
  ``previous * (1 - elapsed_fraction) + current``, where ``previous`` and
  ``current`` are the admitted counts of the previous and current window.

Each ``try_acquire(now_s)`` call returns a ``Decision`` with the allow/deny
outcome, ``retry_after_s`` (0.0 when allowed, otherwise a positive number of
seconds after which a retry at ``now_s + retry_after_s`` is admitted) and the
``remaining`` quota after the decision.

Arithmetic is exact: float inputs are converted through their shortest decimal
representation into ``fractions.Fraction`` values, so ``0.1`` counts as one
tenth rather than its binary approximation.  Admission tolerates only a few
units in the last place of the timestamp, so a retry issued at
``now_s + retry_after_s`` is admitted even when that float sum is rounded at
large timestamps.

``simulate`` replays a trace of non-decreasing timestamps through a limiter and
aggregates the decisions into ``SimulationResult`` statistics.  Invalid
parameters, non-finite timestamps and non-monotonic traces raise ``ValueError``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction
from typing import Union

__all__ = [
    "Decision",
    "SimulationResult",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate",
]

# Admission tolerance in units of the timestamp's last place.
_TIME_ULPS = 8

Number = Union[int, float]


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``remaining`` is the quota left after this decision: tokens for a token
    bucket, admissions left in the sliding window estimate otherwise.
    """

    timestamp_s: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions plus aggregate rejection statistics."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    denied: int
    rejection_rate: float
    max_retry_after_s: float


def _finite(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite real number")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be a finite real number") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite real number")
    return result


def _positive(name: str, value: object) -> float:
    result = _finite(name, value)
    if result <= 0.0:
        raise ValueError(f"{name} must be positive")
    return result


def _timestamp(name: str, value: object) -> float:
    return _finite(name, value)


def _exact(value: float) -> Fraction:
    """Exact rational value of the shortest decimal representation."""
    return Fraction(repr(value))


def _tolerance(now_f: float) -> Fraction:
    return Fraction(_TIME_ULPS * math.ulp(max(abs(now_f), 1.0)))


def _ceil_float(value: Fraction) -> float:
    """Smallest float not below ``value`` (value must be positive)."""
    result = float(value)
    if Fraction(result) < value:
        result = math.nextafter(result, math.inf)
    return result


class TokenBucket:
    """Token bucket with continuous refill driven by explicit timestamps."""

    def __init__(self, rate_per_s: Number, capacity: Number, start_s: Number = 0.0) -> None:
        self.rate_per_s = _positive("rate_per_s", rate_per_s)
        self.capacity = _positive("capacity", capacity)
        if self.capacity < 1.0:
            raise ValueError("capacity must be at least 1 token")
        self.start_s = _timestamp("start_s", start_s)
        self._rate = _exact(self.rate_per_s)
        self._capacity = _exact(self.capacity)
        self._tokens = self._capacity
        self._last = _exact(self.start_s)

    def try_acquire(self, now_s: Number) -> Decision:
        """Attempt to consume one token at ``now_s``."""
        now_f = _timestamp("now_s", now_s)
        now = _exact(now_f)
        if now < self._last:
            raise ValueError("timestamps must be non-decreasing")

        tokens = min(self._capacity, self._tokens + (now - self._last) * self._rate)
        wait = max(Fraction(0), (1 - tokens) / self._rate)
        self._last = now

        if wait <= _tolerance(now_f):
            tokens = max(Fraction(0), tokens - 1)
            self._tokens = tokens
            return Decision(now_f, True, 0.0, float(tokens))

        self._tokens = tokens
        return Decision(now_f, False, _ceil_float(wait), float(tokens))


class SlidingWindowCounter:
    """Sliding-window counter over two fixed windows of ``window_s`` seconds."""

    def __init__(self, limit: int, window_s: Number, start_s: Number = 0.0) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError("limit must be a positive integer")
        if limit < 1:
            raise ValueError("limit must be a positive integer")
        self.limit = limit
        self.window_s = _positive("window_s", window_s)
        self.start_s = _timestamp("start_s", start_s)
        self._window = _exact(self.window_s)
        self._last = _exact(self.start_s)
        self._index = math.floor(self._last / self._window)
        self._previous = 0
        self._current = 0

    def _advance(self, index: int) -> None:
        if index == self._index:
            return
        if index == self._index + 1:
            self._previous = self._current
        else:
            self._previous = 0
        self._current = 0
        self._index = index

    def _estimate(self, now: Fraction) -> Fraction:
        offset = now - self._index * self._window
        fraction = offset / self._window
        return self._previous * (1 - fraction) + self._current

    def _wait(self, now: Fraction) -> Fraction:
        """Exact seconds until one more admission fits the limit."""
        room = self.limit - 1
        window = self._window
        index = self._index
        fraction = (now - index * window) / window
        if self._previous * (1 - fraction) + self._current <= room:
            return Fraction(0)
        if self._previous > 0 and self._current <= room:
            # Estimate decreases linearly in this window; solve for the crossing.
            crossing = 1 - Fraction(room - self._current, self._previous)
            return (index + crossing) * window - now
        # Next window starts with previous = current count and current = 0.
        if self._current <= room:
            return (index + 1) * window - now
        if room > 0:
            crossing = 1 - Fraction(room, self._current)
            return (index + 1 + crossing) * window - now
        return (index + 2) * window - now

    def try_acquire(self, now_s: Number) -> Decision:
        """Attempt to admit one request at ``now_s``."""
        now_f = _timestamp("now_s", now_s)
        now = _exact(now_f)
        if now < self._last:
            raise ValueError("timestamps must be non-decreasing")
        self._last = now
        self._advance(math.floor(now / self._window))

        wait = self._wait(now)
        if wait <= _tolerance(now_f):
            self._current += 1
            remaining = max(Fraction(0), self.limit - self._estimate(now))
            return Decision(now_f, True, 0.0, float(remaining))

        remaining = max(Fraction(0), self.limit - self._estimate(now))
        return Decision(now_f, False, _ceil_float(wait), float(remaining))


def simulate(limiter: Union[TokenBucket, SlidingWindowCounter], trace: Iterable[Number]) -> SimulationResult:
    """Replay ``trace`` (non-decreasing timestamps) through ``limiter``."""
    timestamps = [_timestamp("timestamp", value) for value in trace]
    for earlier, later in zip(timestamps, timestamps[1:]):
        if later < earlier:
            raise ValueError("trace timestamps must be non-decreasing")

    decisions = tuple(limiter.try_acquire(value) for value in timestamps)
    total = len(decisions)
    allowed = sum(1 for decision in decisions if decision.allowed)
    denied = total - allowed
    rejection_rate = denied / total if total else 0.0
    max_retry = max((decision.retry_after_s for decision in decisions), default=0.0)
    return SimulationResult(
        decisions=decisions,
        total=total,
        allowed=allowed,
        denied=denied,
        rejection_rate=rejection_rate,
        max_retry_after_s=max_retry,
    )
