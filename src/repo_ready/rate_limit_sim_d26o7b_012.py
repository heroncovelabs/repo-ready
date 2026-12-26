"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven purely by explicit timestamps (seconds,
float) so that runs are reproducible; no wall-clock is ever read:

- :class:`TokenBucket` refills ``rate`` tokens per second up to ``capacity``;
  each request costs one token.
- :class:`SlidingWindowCounter` allows ``limit`` requests per ``window_s``
  seconds using two fixed windows: the estimate is the previous window's count
  times the share of it still overlapping the sliding window, plus the count
  admitted in the current window.

Arithmetic is exact. Every float input is read through its shortest decimal
representation (``repr``) and converted to :class:`fractions.Fraction`, so
``0.1`` means one tenth, ten refills of ``0.1`` give exactly one token, and a
request that returns exactly ``retry_after_s`` later (computed as ``now +
retry_after_s`` in float arithmetic) is admitted. ``retry_after_s`` is the
smallest float for which that holds.

Invalid parameters and non-monotonic timestamps raise :class:`ValueError`
(fail-closed).
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction

__all__ = [
    "Decision",
    "SimulationResult",
    "SimulationStats",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate",
]


def _exact(value: float | int) -> Fraction:
    """Return the exact decimal value of a finite number, read via ``repr``."""
    if isinstance(value, int):
        return Fraction(value)
    return Fraction(repr(float(value)))


def _check_number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def _check_positive(name: str, value: object) -> float:
    number = _check_number(name, value)
    if number <= 0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return number


def _check_timestamp(value: object, previous: float | None) -> float:
    number = _check_number("timestamp", value)
    if previous is not None and number < previous:
        raise ValueError(
            f"timestamps must be monotonic: {number!r} is before {previous!r}"
        )
    return number


def _admit_time_float(now: float, exact_deadline: Fraction) -> float:
    """Smallest float ``r`` such that ``_exact(now + r) >= exact_deadline``."""
    target = float(exact_deadline)
    while _exact(target) < exact_deadline:
        target = math.nextafter(target, math.inf)
    retry = target - now
    while _exact(now + retry) < exact_deadline:
        retry = math.nextafter(retry, math.inf)
    return retry


@dataclass(frozen=True)
class Decision:
    """Outcome of one request at ``time``.

    ``retry_after_s`` is ``0.0`` for allowed requests; for denied requests it is
    strictly positive and ``time + retry_after_s`` is admitted. ``remaining`` is
    the quota left after this decision (tokens, or window slots, may be
    fractional for the sliding window estimate).
    """

    time: float
    allowed: bool
    retry_after_s: float
    remaining: float


class TokenBucket:
    """Token bucket with ``rate`` tokens/second and ``capacity`` tokens.

    The bucket starts full at ``start``. Each :meth:`request` costs one token.
    """

    def __init__(self, rate: float, capacity: float, start: float = 0.0) -> None:
        self.rate = _check_positive("rate", rate)
        self.capacity = _check_positive("capacity", capacity)
        if self.capacity < 1:
            raise ValueError(
                f"capacity must be at least 1 token, got {capacity!r}"
            )
        self._rate = _exact(self.rate)
        self._capacity = _exact(self.capacity)
        self._last = _check_number("start", start)
        self._tokens = self._capacity

    def _refill(self, now: float) -> None:
        self._tokens = min(
            self._capacity,
            self._tokens + (_exact(now) - _exact(self._last)) * self._rate,
        )
        self._last = now

    def request(self, now: float) -> Decision:
        """Process one request at ``now`` and return its decision."""
        now = _check_timestamp(now, self._last)
        self._refill(now)
        if self._tokens >= 1:
            self._tokens -= 1
            return Decision(now, True, 0.0, float(self._tokens))
        deadline = _exact(now) + (1 - self._tokens) / self._rate
        retry = _admit_time_float(now, deadline)
        return Decision(now, False, retry, float(self._tokens))


class SlidingWindowCounter:
    """Sliding-window counter allowing ``limit`` requests per ``window_s``.

    Windows are fixed intervals ``[k*window_s, (k+1)*window_s)``. At time ``t``
    in window ``k`` with fraction ``f`` elapsed, the estimate is
    ``previous * (1 - f) + current`` where ``previous`` and ``current`` are the
    admitted counts of windows ``k-1`` and ``k``. A request is admitted while
    ``estimate + 1 <= limit``.
    """

    def __init__(self, limit: int, window_s: float) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError(f"limit must be an integer, got {limit!r}")
        if limit < 1:
            raise ValueError(f"limit must be at least 1, got {limit!r}")
        self.limit = limit
        self.window_s = _check_positive("window_s", window_s)
        self._window = _exact(self.window_s)
        self._index = 0
        self._previous = 0
        self._current = 0
        self._last: float | None = None

    def _advance(self, now: float) -> None:
        index = math.floor(_exact(now) / self._window)
        if index > self._index:
            self._previous = self._current if index == self._index + 1 else 0
            self._current = 0
            self._index = index

    def _estimate(self, now: float) -> Fraction:
        start = self._index * self._window
        fraction = (_exact(now) - start) / self._window
        return self._previous * (1 - fraction) + self._current

    def request(self, now: float) -> Decision:
        """Process one request at ``now`` and return its decision."""
        now = _check_timestamp(now, self._last)
        self._last = now
        self._advance(now)
        estimate = self._estimate(now)
        if estimate + 1 <= self.limit:
            self._current += 1
            remaining = self.limit - self._estimate(now)
            return Decision(now, True, 0.0, max(0.0, float(remaining)))
        deadline = self._earliest_admit(now)
        retry = _admit_time_float(now, deadline)
        remaining = max(0.0, float(self.limit - estimate))
        return Decision(now, False, retry, remaining)

    def _earliest_admit(self, now: float) -> Fraction:
        """Exact earliest time after ``now`` at which a request is admitted.

        Denials do not change counts, so only the next two windows need to be
        examined: at window ``index+2`` the previous count is zero.
        """
        limit = self.limit
        for offset in range(3):
            k = self._index + offset
            if offset == 0:
                previous, current = self._previous, self._current
            elif offset == 1:
                previous, current = self._current, 0
            else:
                previous, current = 0, 0
            if current + 1 > limit:
                continue
            if previous + current + 1 <= limit:
                return max(_exact(now), k * self._window)
            if previous <= 0:
                continue
            fraction = 1 - Fraction(limit - 1 - current, previous)
            if fraction < 1:
                return (k + fraction) * self._window
        raise AssertionError("sliding window deadline not found")  # pragma: no cover


@dataclass(frozen=True)
class SimulationStats:
    """Aggregate counts for one simulated trace."""

    total: int
    allowed: int
    denied: int
    rejection_rate: float
    max_retry_after_s: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions plus aggregate statistics."""

    decisions: tuple[Decision, ...]
    stats: SimulationStats


def simulate(
    limiter: TokenBucket | SlidingWindowCounter, trace: Iterable[float]
) -> SimulationResult:
    """Feed request timestamps ``trace`` through ``limiter`` in order.

    Timestamps must be finite and non-decreasing; otherwise ``ValueError`` is
    raised before the offending request is processed.
    """
    decisions: list[Decision] = []
    for timestamp in trace:
        decisions.append(limiter.request(timestamp))
    total = len(decisions)
    allowed = sum(1 for d in decisions if d.allowed)
    denied = total - allowed
    rejection_rate = denied / total if total else 0.0
    max_retry = max((d.retry_after_s for d in decisions if not d.allowed), default=0.0)
    stats = SimulationStats(total, allowed, denied, rejection_rate, max_retry)
    return SimulationResult(tuple(decisions), stats)
