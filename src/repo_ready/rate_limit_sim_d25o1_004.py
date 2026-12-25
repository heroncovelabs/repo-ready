"""Deterministic token-bucket and sliding-window-counter rate-limit simulators.

Pure standard library.  Limiters never read the wall clock: every call is
driven by an explicit float timestamp in seconds supplied by the caller, so
a trace always replays to the same decisions::

    bucket = TokenBucket(rate_per_s=2.0, capacity=5.0)
    result = simulate(bucket, [0.0, 0.0, 0.1, (0.2, 2.0)])
    result.rejected, result.decisions[-1].retry_after_s

``TokenBucket``
    Holds up to ``capacity`` tokens and refills continuously at
    ``rate_per_s``.  A request of ``cost`` tokens is allowed when enough
    tokens are available; otherwise ``retry_after_s`` is the time until the
    bucket has refilled enough.

``SlidingWindowCounter``
    Counts requests in fixed windows of ``window_s`` seconds aligned to
    timestamp 0 and estimates the sliding count as
    ``previous * (1 - elapsed / window_s) + current``.  A request is allowed
    when the estimate plus ``cost`` stays within ``limit``.

Invalid input fails closed with :class:`ValueError`: non-positive or
non-finite rates, capacities, limits, windows and costs, a cost that could
never be admitted, and timestamps that are not finite or go backwards.
Denied requests consume nothing.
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

# Absorbs float rounding so e.g. 10 refills of 0.1 tokens admit a 1-token request.
_EPS = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request."""

    timestamp: float
    cost: float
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


def _positive(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return value


def _timestamp(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"timestamp must be a number, got {value!r}")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"timestamp must be finite, got {value!r}")
    return value


class _Limiter:
    """Shared timestamp bookkeeping for the limiters."""

    _max_cost: float

    def __init__(self) -> None:
        self._last_ts: float | None = None

    def _check(self, timestamp: float, cost: float) -> tuple[float, float]:
        ts = _timestamp(timestamp)
        cost = _positive("cost", cost)
        if cost > self._max_cost:
            raise ValueError(f"cost {cost!r} exceeds the maximum admissible {self._max_cost!r}")
        if self._last_ts is not None and ts < self._last_ts:
            raise ValueError(f"timestamp {ts!r} precedes previous timestamp {self._last_ts!r}")
        return ts, cost


class TokenBucket(_Limiter):
    """Continuously refilling token bucket that starts full."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        super().__init__()
        self.rate_per_s = _positive("rate_per_s", rate_per_s)
        self.capacity = _positive("capacity", capacity)
        self._max_cost = self.capacity
        self._tokens = self.capacity

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        ts, cost = self._check(timestamp, cost)
        if self._last_ts is not None:
            refill = (ts - self._last_ts) * self.rate_per_s
            self._tokens = min(self.capacity, self._tokens + refill)
        self._last_ts = ts
        if self._tokens + _EPS >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(ts, cost, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(ts, cost, False, retry_after, self._tokens)


class SlidingWindowCounter(_Limiter):
    """Sliding-window estimate built from fixed windows aligned to timestamp 0."""

    def __init__(self, limit: float, window_s: float) -> None:
        super().__init__()
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        self._max_cost = self.limit
        self._window_index: int | None = None
        self._previous = 0.0
        self._current = 0.0

    def _advance(self, ts: float) -> None:
        index = math.floor(ts / self.window_s)
        if self._window_index is None or index > self._window_index + 1:
            self._previous = 0.0
            self._current = 0.0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0.0
        self._window_index = index

    def _estimate(self, ts: float) -> float:
        elapsed = ts - self._window_index * self.window_s
        weight = max(0.0, 1.0 - elapsed / self.window_s)
        return self._previous * weight + self._current

    def _retry_after(self, ts: float, cost: float) -> float:
        window_start = self._window_index * self.window_s
        headroom = self.limit - cost - self._current
        if headroom >= 0 and self._previous > 0:
            # The previous window's weight decays enough within this window.
            ready = window_start + self.window_s * (1.0 - headroom / self._previous)
        else:
            # Wait for the next window, where the current count becomes the decaying one.
            next_start = window_start + self.window_s
            excess = self._current - (self.limit - cost)
            ready = next_start + (self.window_s * excess / self._current if excess > 0 else 0.0)
        return max(0.0, ready - ts)

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        ts, cost = self._check(timestamp, cost)
        self._advance(ts)
        self._last_ts = ts
        estimate = self._estimate(ts)
        if estimate + cost <= self.limit + _EPS:
            self._current += cost
            return Decision(ts, cost, True, 0.0, max(0.0, self.limit - estimate - cost))
        retry_after = self._retry_after(ts, cost)
        return Decision(ts, cost, False, retry_after, max(0.0, self.limit - estimate))


def _parse_trace(
    limiter: _Limiter, trace: Iterable[float | tuple[float, float]]
) -> list[tuple[float, float]]:
    events: list[tuple[float, float]] = []
    previous: float | None = None
    for item in trace:
        if isinstance(item, tuple):
            if len(item) != 2:
                raise ValueError(f"trace entries must be timestamp or (timestamp, cost), got {item!r}")
            ts, cost = limiter._check(*item)
        else:
            ts, cost = limiter._check(item, 1.0)
        if previous is not None and ts < previous:
            raise ValueError(f"trace is not monotonic: {ts!r} after {previous!r}")
        previous = ts
        events.append((ts, cost))
    return events


def simulate(
    limiter: TokenBucket | SlidingWindowCounter,
    trace: Iterable[float | tuple[float, float]],
) -> SimulationResult:
    """Replay ``trace`` (timestamps or ``(timestamp, cost)`` pairs) through ``limiter``.

    The whole trace is validated before any request is applied, so an invalid
    trace leaves the limiter untouched.
    """
    events = _parse_trace(limiter, trace)
    decisions = tuple(limiter.request(ts, cost) for ts, cost in events)
    allowed = sum(1 for d in decisions if d.allowed)
    total = len(decisions)
    return SimulationResult(
        decisions=decisions,
        total=total,
        allowed=allowed,
        rejected=total - allowed,
        rejection_rate=(total - allowed) / total if total else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
