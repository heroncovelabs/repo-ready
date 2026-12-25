"""Deterministic rate-limit simulators for API quotas.

Pure standard library.  Two limiters are provided, both driven by explicit
float timestamps in seconds (no wall-clock calls):

- :class:`TokenBucket`: holds up to ``capacity`` tokens, starts full, refills
  continuously at ``rate`` tokens per second and admits a request of ``cost``
  tokens when that many are available.  Bursts up to ``capacity`` are absorbed.
- :class:`SlidingWindowCounter`: admits at most ``limit`` requests in any
  window of ``window_s`` seconds, estimated from the current fixed window count
  plus the previous window count weighted by the overlap with the sliding
  window.

Every decision is a :class:`Decision` carrying ``allowed``, ``retry_after_s``
(0.0 when allowed, otherwise the seconds until the request would be admitted
if no other request is made), and ``remaining`` (tokens or admissible slots
left after the decision).

:func:`simulate_token_bucket` and :func:`simulate_sliding_window` replay a
trace of monotonic timestamps and return a :class:`SimulationResult` with the
per-request decisions and aggregate rejection statistics.

Malformed, non-finite, non-positive or non-monotonic inputs raise
:class:`ValueError` (fail-closed).
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field

__all__ = [
    "Decision",
    "SimulationResult",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate_sliding_window",
    "simulate_token_bucket",
]


@dataclass(frozen=True)
class Decision:
    """Outcome of one request at ``timestamp``."""

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions of a trace plus aggregate rejection statistics."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float
    rejected_timestamps: tuple[float, ...] = field(default=())


def _positive(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be a finite positive number, got {value!r}")
    return number


def _timestamp(value: object, name: str = "timestamp") -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def _check_order(timestamp: float, last: float | None) -> None:
    if last is not None and timestamp < last:
        raise ValueError(
            f"timestamps must be monotonic: {timestamp!r} is before {last!r}"
        )


def _cost(value: object, capacity: float) -> float:
    number = _positive(value, "cost")
    if number > capacity:
        raise ValueError(f"cost {value!r} exceeds capacity {capacity!r}")
    return number


class TokenBucket:
    """Token bucket limiter with deterministic, timestamp-driven refill."""

    def __init__(self, rate: float, capacity: float, start: float = 0.0) -> None:
        """Create a bucket refilling ``rate`` tokens/s up to ``capacity``.

        The bucket starts full at time ``start``.  Raises :class:`ValueError`
        when ``rate`` or ``capacity`` is not a finite positive number or when
        ``start`` is not finite.
        """
        self.rate = _positive(rate, "rate")
        self.capacity = _positive(capacity, "capacity")
        self._last = _timestamp(start, "start")
        self._tokens = self.capacity

    @property
    def tokens(self) -> float:
        """Tokens held after the most recent decision (before any refill)."""
        return self._tokens

    def try_acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Refill up to ``timestamp`` and admit or deny a request of ``cost``.

        Raises :class:`ValueError` when ``timestamp`` is before the previous
        call, is not finite, or when ``cost`` is not in ``(0, capacity]``.
        """
        now = _timestamp(timestamp)
        _check_order(now, self._last)
        request = _cost(cost, self.capacity)
        self._tokens = min(self.capacity, self._tokens + (now - self._last) * self.rate)
        self._last = now
        if self._tokens >= request:
            self._tokens -= request
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (request - self._tokens) / self.rate
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window-counter limiter: at most ``limit`` requests per window.

    Requests are counted in fixed windows of ``window_s`` seconds.  The
    estimate for a moment inside window ``i`` is the count of window ``i`` plus
    the count of window ``i - 1`` scaled by the part of window ``i - 1`` that
    still overlaps the sliding window.  Denied requests are not counted.
    """

    def __init__(self, limit: int, window_s: float) -> None:
        """Create a limiter admitting ``limit`` requests per ``window_s`` seconds.

        Raises :class:`ValueError` when ``limit`` is not a positive integer or
        ``window_s`` is not a finite positive number.
        """
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError(f"limit must be a positive integer, got {limit!r}")
        self.limit = limit
        self.window_s = _positive(window_s, "window_s")
        self._index = 0
        self._current = 0
        self._previous = 0
        self._last: float | None = None

    def _roll(self, now: float) -> None:
        index = math.floor(now / self.window_s)
        if index <= self._index:
            return
        self._previous = self._current if index == self._index + 1 else 0
        self._current = 0
        self._index = index

    def _estimate(self, now: float) -> float:
        fraction = (now - self._index * self.window_s) / self.window_s
        fraction = min(max(fraction, 0.0), 1.0)
        return self._previous * (1.0 - fraction) + self._current

    def _retry_after(self, now: float) -> float:
        # Find the earliest time >= now at which the estimate leaves room for
        # one more request.  Within a window the estimate falls linearly while
        # the previous count is fixed; after at most two window rolls the
        # previous count is zero, so the loop always terminates.
        index, previous, current = self._index, self._previous, self._current
        while True:
            start = index * self.window_s
            end = start + self.window_s
            slack = self.limit - 1 - current
            if slack >= 0:
                if previous <= slack:
                    return max(0.0, start - now)
                threshold = start + (1.0 - slack / previous) * self.window_s
                if threshold < end:
                    return max(0.0, threshold - now)
            index += 1
            previous, current = current, 0

    def try_acquire(self, timestamp: float) -> Decision:
        """Roll the windows to ``timestamp`` and admit or deny one request.

        Raises :class:`ValueError` when ``timestamp`` is not finite or is
        before the previous call.
        """
        now = _timestamp(timestamp)
        _check_order(now, self._last)
        self._last = now
        self._roll(now)
        estimate = self._estimate(now)
        if estimate + 1.0 <= self.limit + 1e-9:
            self._current += 1
            remaining = max(0.0, self.limit - self._estimate(now))
            return Decision(now, True, 0.0, remaining)
        remaining = max(0.0, self.limit - estimate)
        return Decision(now, False, self._retry_after(now), remaining)


def _summarise(decisions: list[Decision]) -> SimulationResult:
    total = len(decisions)
    rejected = [d.timestamp for d in decisions if not d.allowed]
    return SimulationResult(
        decisions=tuple(decisions),
        total=total,
        allowed=total - len(rejected),
        rejected=len(rejected),
        rejection_rate=len(rejected) / total if total else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
        rejected_timestamps=tuple(rejected),
    )


def _trace(timestamps: Iterable[float]) -> list[float]:
    trace: list[float] = []
    last: float | None = None
    for value in timestamps:
        now = _timestamp(value, "trace timestamp")
        _check_order(now, last)
        trace.append(now)
        last = now
    return trace


def simulate_token_bucket(
    trace: Iterable[float],
    *,
    rate: float,
    capacity: float,
    cost: float = 1.0,
    start: float | None = None,
) -> SimulationResult:
    """Replay ``trace`` (monotonic request timestamps) through a token bucket.

    The bucket starts full at ``start`` (default: the first timestamp).  An
    empty trace yields an empty result.  Raises :class:`ValueError` for an
    invalid trace, rate, capacity, cost or start.
    """
    timestamps = _trace(trace)
    if not timestamps:
        _positive(rate, "rate")
        _positive(capacity, "capacity")
        return _summarise([])
    begin = timestamps[0] if start is None else start
    bucket = TokenBucket(rate, capacity, start=begin)
    decisions = [bucket.try_acquire(t, cost) for t in timestamps]
    return _summarise(decisions)


def simulate_sliding_window(
    trace: Iterable[float], *, limit: int, window_s: float
) -> SimulationResult:
    """Replay ``trace`` (monotonic request timestamps) through a sliding window.

    An empty trace yields an empty result.  Raises :class:`ValueError` for an
    invalid trace, limit or window.
    """
    timestamps = _trace(trace)
    counter = SlidingWindowCounter(limit, window_s)
    return _summarise([counter.try_acquire(t) for t in timestamps])
