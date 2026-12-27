"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven by explicit float timestamps (seconds)
and using only the standard library:

* :class:`TokenBucket` - refills continuously at ``rate_per_s`` tokens per
  second up to ``capacity`` tokens; each admitted request costs one token.
* :class:`SlidingWindowCounter` - two fixed windows of ``window_s`` seconds.
  The estimate is ``previous * overlap + current`` where ``overlap`` is the
  share of the previous window that still overlaps the sliding window.

Arithmetic is exact: each float timestamp or parameter is read through its
shortest decimal representation (``repr``) and converted to a
:class:`fractions.Fraction`.  This keeps values such as ``0.1`` or ``0.3``
exact, so ten refills of ``0.1`` add up to exactly one token and a request
retried at exactly ``now + retry_after_s`` is admitted.  ``retry_after_s`` is
rounded upward to the float grid when needed so that the float sum
``now + retry_after_s`` is never before the moment the request becomes
admissible.

Invalid parameters and non-monotonic or non-finite timestamps raise
``ValueError`` (fail-closed).  :func:`simulate_trace` runs a bursty trace
through a limiter and returns per-request decisions and aggregate rejection
statistics.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from fractions import Fraction

__all__ = [
    "Decision",
    "SlidingWindowCounter",
    "TokenBucket",
    "TraceReport",
    "simulate_trace",
]


def _exact(value: object, name: str) -> Fraction:
    """Return the exact decimal value of a finite real number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number")
    try:
        as_float = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not math.isfinite(as_float):
        raise ValueError(f"{name} must be finite")
    return Fraction(repr(as_float))


def _positive(value: object, name: str) -> Fraction:
    exact = _exact(value, name)
    if exact <= 0:
        raise ValueError(f"{name} must be positive")
    return exact


def _timestamp(value: object, previous: Fraction | None) -> Fraction:
    exact = _exact(value, "timestamp_s")
    if previous is not None and exact < previous:
        raise ValueError("timestamps must be non-decreasing")
    return exact


def _retry_after(
    now: float, target: Fraction, admits: Callable[[Fraction], bool]
) -> float:
    """Smallest float delay (up to float rounding) that admits at ``now + delay``.

    ``admits`` receives the exact value of the float sum ``now + delay`` as a
    caller would compute it, so the reported delay is safe to add back.
    """
    delay = float(target - Fraction(repr(now)))
    if delay <= 0.0:
        delay = math.ulp(0.0)
    for _ in range(256):
        if admits(Fraction(repr(now + delay))):
            return delay
        delay = delay + math.ulp(now + delay)
    raise ValueError("unable to compute a safe retry_after_s")  # pragma: no cover


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``retry_after_s`` is ``0.0`` for admitted requests.  ``remaining`` is the
    quota left after the decision (tokens for a bucket, requests for a window).
    """

    timestamp_s: float
    allowed: bool
    retry_after_s: float
    remaining: float


class TokenBucket:
    """Token bucket that starts full and refills continuously."""

    def __init__(
        self, rate_per_s: float, capacity: float, start_s: float = 0.0
    ) -> None:
        self._rate = _positive(rate_per_s, "rate_per_s")
        self._capacity = _positive(capacity, "capacity")
        if self._capacity < 1:
            raise ValueError("capacity must be at least 1 token")
        self._last = _exact(start_s, "start_s")
        self._tokens = self._capacity

    def _tokens_at(self, moment: Fraction) -> Fraction:
        refilled = self._tokens + self._rate * (moment - self._last)
        return min(self._capacity, refilled)

    def acquire(self, timestamp_s: float) -> Decision:
        """Request one token at ``timestamp_s``; returns the decision."""
        moment = _timestamp(timestamp_s, self._last)
        tokens = self._tokens_at(moment)
        self._last = moment
        if tokens >= 1:
            self._tokens = tokens - 1
            return Decision(float(timestamp_s), True, 0.0, float(self._tokens))
        self._tokens = tokens
        target = moment + (1 - tokens) / self._rate
        retry = _retry_after(
            float(timestamp_s),
            target,
            lambda when: self._tokens_at_exact(when, moment, tokens) >= 1,
        )
        return Decision(float(timestamp_s), False, retry, float(tokens))

    def _tokens_at_exact(
        self, when: Fraction, moment: Fraction, tokens: Fraction
    ) -> Fraction:
        return min(self._capacity, tokens + self._rate * (when - moment))


class SlidingWindowCounter:
    """Sliding-window counter with two fixed windows of ``window_s`` seconds."""

    def __init__(self, limit: int, window_s: float, start_s: float = 0.0) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError("limit must be an integer")
        if limit < 1:
            raise ValueError("limit must be positive")
        self._limit = limit
        self._window = _positive(window_s, "window_s")
        self._last = _exact(start_s, "start_s")
        self._index = self._window_index(self._last)
        self._previous = 0
        self._current = 0

    def _window_index(self, moment: Fraction) -> int:
        return math.floor(moment / self._window)

    def _estimate(self, moment: Fraction) -> Fraction:
        """Estimated admitted count at ``moment`` for the current state."""
        index = self._window_index(moment)
        if index == self._index:
            overlap = 1 - (moment - self._index * self._window) / self._window
            return self._previous * overlap + self._current
        if index == self._index + 1:
            offset = moment - index * self._window
            return self._current * (1 - offset / self._window)
        return Fraction(0)

    def _next_admit(self) -> Fraction:
        """Earliest moment (after the current state) with room for one request."""
        window = self._window
        start = self._index * window
        slack = self._limit - 1 - self._current
        if slack >= 0 and self._previous > slack:
            offset = window * (1 - Fraction(slack, self._previous))
            if offset < window:
                return start + offset
        next_start = start + window
        if self._current <= self._limit - 1:
            return next_start
        offset = window * (1 - Fraction(self._limit - 1, self._current))
        if offset < window:
            return next_start + offset
        return start + 2 * window

    def acquire(self, timestamp_s: float) -> Decision:
        """Request one slot at ``timestamp_s``; returns the decision."""
        moment = _timestamp(timestamp_s, self._last)
        index = self._window_index(moment)
        if index > self._index:
            self._previous = self._current if index == self._index + 1 else 0
            self._current = 0
            self._index = index
        self._last = moment
        estimate = self._estimate(moment)
        if estimate + 1 <= self._limit:
            self._current += 1
            remaining = max(Fraction(0), self._limit - (estimate + 1))
            return Decision(float(timestamp_s), True, 0.0, float(remaining))
        remaining = max(Fraction(0), self._limit - estimate)
        target = self._next_admit()
        state = (self._index, self._previous, self._current)
        retry = _retry_after(
            float(timestamp_s),
            target,
            lambda when: self._admits_from(state, when),
        )
        return Decision(float(timestamp_s), False, retry, float(remaining))

    def _admits_from(self, state: tuple[int, int, int], when: Fraction) -> bool:
        saved = (self._index, self._previous, self._current)
        try:
            self._index, self._previous, self._current = state
            return self._estimate(when) + 1 <= self._limit
        finally:
            self._index, self._previous, self._current = saved


@dataclass(frozen=True)
class TraceReport:
    """Per-request decisions and aggregate rejection statistics."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    denied: int
    rejection_rate: float
    max_retry_after_s: float


def simulate_trace(
    limiter: TokenBucket | SlidingWindowCounter, timestamps: Iterable[float]
) -> TraceReport:
    """Run a request trace through ``limiter`` and aggregate the decisions.

    Timestamps must be finite and non-decreasing; otherwise ``ValueError`` is
    raised before any request is applied to the limiter.  The limiter is
    mutated by the run.
    """
    stamps = list(timestamps)
    previous: Fraction | None = None
    for value in stamps:
        previous = _timestamp(value, previous)
    decisions = tuple(limiter.acquire(value) for value in stamps)
    total = len(decisions)
    allowed = sum(1 for decision in decisions if decision.allowed)
    denied = total - allowed
    rejection_rate = denied / total if total else 0.0
    max_retry = max((d.retry_after_s for d in decisions), default=0.0)
    return TraceReport(
        decisions=decisions,
        total=total,
        allowed=allowed,
        denied=denied,
        rejection_rate=rejection_rate,
        max_retry_after_s=max_retry,
    )
