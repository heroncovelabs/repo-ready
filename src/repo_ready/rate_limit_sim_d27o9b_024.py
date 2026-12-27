"""Deterministic rate-limit simulators: token bucket and sliding-window counter.

All time is supplied explicitly as float timestamps in seconds; no wall-clock
calls are made. Arithmetic is performed exactly with ``fractions.Fraction``
on the decimal values the caller supplied (via their shortest ``repr``), so
that e.g. ten refills of 0.1 add up to exactly one token. Admission allows a
small slack (1 ns plus a few float ulps of the timestamp) so that a caller who
retries at ``float(t + retry_after_s)`` is admitted.

Invalid parameters and non-monotonic traces raise ``ValueError`` (fail-closed).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from decimal import Decimal
from fractions import Fraction
from typing import Iterable, List, Union

__all__ = [
    "Decision",
    "RateLimiter",
    "RejectionStats",
    "SimulationReport",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate",
    "validate_trace",
]

Number = Union[int, float]

# Requests may be admitted up to this many seconds early (plus a few float ulps
# of the timestamp) so that a caller retrying at float(t + retry_after_s) succeeds.
_BASE_SLACK_S = Fraction(1, 10**9)
_ULPS_OF_SLACK = 8


def _check_number(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")


def _positive(name: str, value: object) -> Fraction:
    _check_number(name, value)
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return _exact(value)


def _exact(value: Number) -> Fraction:
    if isinstance(value, int):
        return Fraction(value)
    return Fraction(Decimal(repr(float(value))))


def _slack(timestamp: Number) -> Fraction:
    """Seconds of admission slack for a timestamp (absorbs float rounding)."""
    ulp = math.ulp(float(timestamp))
    return _BASE_SLACK_S + _ULPS_OF_SLACK * _exact(ulp)


def _ceil_float(value: Fraction) -> float:
    """Return a float that is >= value (so waiting it out is always enough)."""
    approx = float(value)
    if Fraction(approx) < value:
        approx = math.nextafter(approx, math.inf)
    return approx


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request."""

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class RejectionStats:
    total: int
    allowed: int
    rejected: int
    rejection_rate: float


@dataclass(frozen=True)
class SimulationReport:
    decisions: List[Decision] = field(default_factory=list)
    stats: RejectionStats = RejectionStats(0, 0, 0, 0.0)


def validate_trace(timestamps: Iterable[Number]) -> List[float]:
    """Check a request trace is finite and non-decreasing; return it as floats."""
    result: List[float] = []
    previous: Fraction | None = None
    for index, ts in enumerate(timestamps):
        _check_number(f"timestamp[{index}]", ts)
        current = _exact(ts)
        if previous is not None and current < previous:
            raise ValueError(
                f"timestamps must be non-decreasing: timestamp[{index}]={ts!r} "
                f"is before previous {float(previous)!r}"
            )
        previous = current
        result.append(float(ts))
    return result


class RateLimiter:
    """Common interface: ``request(timestamp) -> Decision`` with monotonic time."""

    def __init__(self) -> None:
        self._last: Fraction | None = None

    def _advance(self, timestamp: Number) -> Fraction:
        _check_number("timestamp", timestamp)
        now = _exact(timestamp)
        if self._last is not None and now < self._last:
            raise ValueError(
                f"timestamp {timestamp!r} is before last timestamp {float(self._last)!r}"
            )
        self._last = now
        return now

    def request(self, timestamp: Number) -> Decision:  # pragma: no cover - abstract
        raise NotImplementedError


class TokenBucket(RateLimiter):
    """Token bucket that starts full, refills at ``rate_per_s`` up to ``capacity``."""

    def __init__(self, rate_per_s: Number, capacity: Number) -> None:
        super().__init__()
        self._rate = _positive("rate_per_s", rate_per_s)
        self._capacity = _positive("capacity", capacity)
        self._tokens = self._capacity

    def request(self, timestamp: Number, cost: Number = 1) -> Decision:
        cost_exact = _positive("cost", cost)
        if cost_exact > self._capacity:
            raise ValueError(f"cost {cost!r} exceeds capacity {float(self._capacity)!r}")
        previous = self._last
        now = self._advance(timestamp)
        elapsed = now - previous if previous is not None else Fraction(0)
        self._tokens = min(self._capacity, self._tokens + self._rate * elapsed)

        slack = _slack(timestamp)
        if self._tokens + self._rate * slack >= cost_exact:
            self._tokens = max(Fraction(0), self._tokens - cost_exact)
            return Decision(float(timestamp), True, 0.0, float(self._tokens))

        deficit = cost_exact - self._tokens
        retry = _ceil_float(deficit / self._rate)
        return Decision(float(timestamp), False, retry, float(self._tokens))


class SlidingWindowCounter(RateLimiter):
    """Sliding-window counter over fixed windows of ``window_s`` seconds.

    estimate = previous_count * overlap + current_count, where ``overlap`` is
    the share of the previous window that still lies within the sliding window.
    A request is admitted when ``estimate + 1 <= limit``.
    """

    def __init__(self, limit: Number, window_s: Number) -> None:
        super().__init__()
        self._limit = _positive("limit", limit)
        self._window = _positive("window_s", window_s)
        self._index: int | None = None
        self._current = Fraction(0)
        self._previous = Fraction(0)

    def _roll(self, now: Fraction) -> None:
        index = math.floor(now / self._window)
        if self._index is None:
            self._index = index
        elif index > self._index:
            self._previous = self._current if index == self._index + 1 else Fraction(0)
            self._current = Fraction(0)
            self._index = index

    def _estimate(self, now: Fraction) -> Fraction:
        assert self._index is not None
        position = (now - self._index * self._window) / self._window
        return self._previous * (1 - position) + self._current

    def _wait_until(self, now: Fraction) -> Fraction:
        """Earliest exact time >= now at which one more request is admitted.

        Walks forward window by window: within a window the estimate falls
        linearly as the previous window's share expires; when the current
        window is already full, the next window starts with it as "previous".
        """
        assert self._index is not None
        index, current, previous = self._index, self._current, self._previous
        start = index * self._window
        while True:
            headroom = self._limit - 1 - current
            if headroom >= 0:
                if previous <= headroom:
                    return max(now, start)
                needed_x = 1 - headroom / previous
                if needed_x < 1:
                    return max(now, start + needed_x * self._window)
            # Current window is full (or still too high): move to next window.
            start += self._window
            previous, current = current, Fraction(0)
            index += 1

    def request(self, timestamp: Number) -> Decision:
        now = self._advance(timestamp)
        self._roll(now)
        estimate = self._estimate(now)

        slack = _slack(timestamp)
        # Admission may run up to `slack` seconds early: the previous window's
        # contribution falls at rate previous/window per second.
        relief = self._previous * slack / self._window
        if estimate + 1 - relief <= self._limit:
            self._current += 1
            estimate = self._estimate(now)
            remaining = max(Fraction(0), self._limit - estimate)
            return Decision(float(timestamp), True, 0.0, float(remaining))

        remaining = max(Fraction(0), self._limit - estimate)
        target = self._wait_until(now)
        retry = _ceil_float(target - now)
        if retry <= 0.0:  # pragma: no cover - denial implies a positive wait
            retry = math.ulp(0.0)
        return Decision(float(timestamp), False, retry, float(remaining))


def simulate(limiter: RateLimiter, timestamps: Iterable[Number]) -> SimulationReport:
    """Replay a bursty trace through ``limiter`` and aggregate rejection stats.

    The whole trace is validated before any request is processed.
    """
    trace = validate_trace(timestamps)
    decisions = [limiter.request(ts) for ts in trace]
    total = len(decisions)
    allowed = sum(1 for d in decisions if d.allowed)
    rejected = total - allowed
    rate = rejected / total if total else 0.0
    stats = RejectionStats(total=total, allowed=allowed, rejected=rejected, rejection_rate=rate)
    return SimulationReport(decisions=decisions, stats=stats)
