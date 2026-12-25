"""Deterministic token-bucket and sliding-window-counter rate-limit simulators.

Both limiters are driven entirely by explicit float timestamps (seconds); no
wall clock is ever read, so a trace always replays to the same decisions.

Token bucket
------------
The bucket starts full with ``capacity`` tokens and refills continuously at
``refill_rate_per_s`` up to ``capacity``.  A request of ``cost`` tokens is
allowed when the bucket holds at least ``cost`` tokens; otherwise it is denied
and ``retry_after_s = (cost - tokens) / refill_rate_per_s``.

Sliding window counter
----------------------
Time is split into fixed windows of ``window_s`` seconds aligned at ``0.0``.
The load at time ``t`` is estimated by weighting the previous window's count
by the fraction of it still inside the sliding window::

    estimate = previous_count * (1 - elapsed / window_s) + current_count

A request is allowed when ``estimate + cost <= limit``.  ``retry_after_s`` is
the shortest wait after which the same request would be allowed, assuming no
other requests arrive in between.

Both limiters reject non-positive or non-finite parameters, timestamps that
move backwards, and costs that could never be satisfied, with
:class:`ValueError`.  Only the Python standard library is used.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "Decision",
    "SimulationResult",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate",
]

# Tolerance absorbing float rounding so that waiting exactly ``retry_after_s``
# is always enough for the retried request to be allowed.
_EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request."""

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions plus aggregate rejection statistics."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


def _positive(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return float(value)


def _timestamp(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"timestamp must be a number, got {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"timestamp must be finite, got {value!r}")
    return float(value)


class _Limiter:
    def __init__(self) -> None:
        self._last_ts: float | None = None

    def _advance(self, timestamp: object) -> float:
        ts = _timestamp(timestamp)
        if self._last_ts is not None and ts < self._last_ts:
            raise ValueError(
                f"timestamp {ts!r} is earlier than previous timestamp {self._last_ts!r}"
            )
        self._last_ts = ts
        return ts

    @property
    def last_timestamp(self) -> float | None:
        return self._last_ts

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        raise NotImplementedError


class TokenBucket(_Limiter):
    """Token bucket that starts full and refills continuously."""

    def __init__(self, capacity: float, refill_rate_per_s: float) -> None:
        super().__init__()
        self.capacity = _positive("capacity", capacity)
        self.refill_rate_per_s = _positive("refill_rate_per_s", refill_rate_per_s)
        self._tokens = self.capacity

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        cost = _positive("cost", cost)
        if cost > self.capacity:
            raise ValueError(f"cost {cost!r} exceeds capacity {self.capacity!r}")
        previous = self._last_ts
        ts = self._advance(timestamp)
        if previous is not None:
            refill = (ts - previous) * self.refill_rate_per_s
            self._tokens = min(self.capacity, self._tokens + refill)

        if self._tokens + _EPSILON >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(ts, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.refill_rate_per_s
        return Decision(ts, False, retry_after, self._tokens)


class SlidingWindowCounter(_Limiter):
    """Sliding window counter weighting the previous fixed window's count."""

    def __init__(self, limit: float, window_s: float) -> None:
        super().__init__()
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        self._window_index: int | None = None
        self._previous_count = 0.0
        self._current_count = 0.0

    def _roll(self, ts: float) -> None:
        index = math.floor(ts / self.window_s)
        if self._window_index is None or index - self._window_index >= 2:
            self._previous_count = 0.0
            self._current_count = 0.0
        elif index == self._window_index + 1:
            self._previous_count = self._current_count
            self._current_count = 0.0
        self._window_index = index

    def _estimate(self, elapsed: float) -> float:
        weight = 1.0 - elapsed / self.window_s
        return self._previous_count * weight + self._current_count

    def _retry_after(self, elapsed: float, cost: float) -> float:
        window = self.window_s
        headroom = self.limit - cost - self._current_count
        if headroom + _EPSILON >= 0:
            # Wait for enough of the previous window to slide out.
            return max(0.0, window * (1.0 - headroom / self._previous_count) - elapsed)
        # Wait for the next window, then for the current count to slide out.
        into_next = window * (1.0 - (self.limit - cost) / self._current_count)
        return (window - elapsed) + max(0.0, into_next)

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        cost = _positive("cost", cost)
        if cost > self.limit:
            raise ValueError(f"cost {cost!r} exceeds limit {self.limit!r}")
        ts = self._advance(timestamp)
        self._roll(ts)
        elapsed = ts - self._window_index * self.window_s

        estimate = self._estimate(elapsed)
        if estimate + cost <= self.limit + _EPSILON:
            self._current_count += cost
            remaining = max(0.0, self.limit - estimate - cost)
            return Decision(ts, True, 0.0, remaining)
        remaining = max(0.0, self.limit - estimate)
        return Decision(ts, False, self._retry_after(elapsed, cost), remaining)


def simulate(limiter: _Limiter, timestamps: Iterable[float]) -> SimulationResult:
    """Replay a trace of request timestamps (one unit of cost each).

    The whole trace is validated before any request is applied, so an invalid
    trace leaves the limiter untouched.
    """
    trace = [_timestamp(ts) for ts in timestamps]
    previous = limiter.last_timestamp
    for ts in trace:
        if previous is not None and ts < previous:
            raise ValueError(
                f"trace is not monotonic: {ts!r} follows {previous!r}"
            )
        previous = ts

    decisions = tuple(limiter.request(ts) for ts in trace)
    allowed = sum(1 for d in decisions if d.allowed)
    total = len(decisions)
    rejected = total - allowed
    return SimulationResult(
        decisions=decisions,
        total=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / total if total else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
