"""Deterministic rate-limit simulators for API quotas.

Two classic limiters are modelled, both driven purely by caller-supplied float
timestamps (seconds) so simulations are reproducible and never read a clock:

* :class:`TokenBucket` holds up to ``capacity`` tokens and refills
  continuously at ``rate`` tokens per second.  A full bucket absorbs a burst
  of ``capacity`` requests at once.
* :class:`SlidingWindowCounter` keeps request counts for fixed windows of
  ``window_s`` seconds aligned to multiples of ``window_s`` and estimates the
  rolling count as ``previous * (1 - elapsed / window_s) + current``.

Each request yields a :class:`Decision` with the allow/deny outcome, the wait
until the same request would be allowed (``retry_after_s``) and the remaining
quota.  Denied requests consume nothing.  :func:`simulate` replays a whole
trace and adds aggregate rejection statistics.

Invalid parameters, non-finite timestamps and timestamps that go backwards
raise ``ValueError`` before any limiter state changes.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

# Absorbs float rounding so a request retried exactly ``retry_after_s`` later
# is allowed.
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


def _positive(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return float(value)


def _timestamp(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    if not math.isfinite(value):
        raise ValueError("timestamp must be finite")
    return float(value)


class _Limiter:
    """Shared timestamp and cost validation."""

    _limit: float

    def __init__(self) -> None:
        self._last_ts: float | None = None

    def _check_request(self, timestamp: float, cost: float) -> tuple[float, float]:
        ts = _timestamp(timestamp)
        if self._last_ts is not None and ts < self._last_ts:
            raise ValueError("timestamps must be non-decreasing")
        cost = _positive("cost", cost)
        if cost > self._limit:
            raise ValueError("cost exceeds limiter capacity and can never be allowed")
        return ts, cost


class TokenBucket(_Limiter):
    """Token bucket starting full, refilling at ``rate`` tokens per second."""

    def __init__(self, rate: float, capacity: float) -> None:
        super().__init__()
        self.rate = _positive("rate", rate)
        self.capacity = _positive("capacity", capacity)
        self._limit = self.capacity
        self._tokens = self.capacity

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        ts, cost = self._check_request(timestamp, cost)
        if self._last_ts is not None:
            elapsed = ts - self._last_ts
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate)
        self._last_ts = ts

        if self._tokens + _EPSILON >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(ts, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate
        return Decision(ts, False, retry_after, self._tokens)


class SlidingWindowCounter(_Limiter):
    """Sliding-window counter allowing ``limit`` requests per ``window_s``."""

    def __init__(self, limit: float, window_s: float) -> None:
        super().__init__()
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        self._limit = self.limit
        self._window_start: float | None = None
        self._previous = 0.0
        self._current = 0.0

    def _advance(self, ts: float) -> None:
        start = math.floor(ts / self.window_s) * self.window_s
        if self._window_start is None:
            self._window_start = start
        elif start > self._window_start:
            windows_passed = round((start - self._window_start) / self.window_s)
            self._previous = self._current if windows_passed == 1 else 0.0
            self._current = 0.0
            self._window_start = start

    def _estimate(self, ts: float) -> float:
        elapsed = ts - self._window_start
        return self._previous * (1.0 - elapsed / self.window_s) + self._current

    def _retry_after(self, ts: float, cost: float) -> float:
        window_end = self._window_start + self.window_s
        # Within the current window only the previous window's weight decays.
        headroom = self.limit - self._current - cost
        if headroom >= 0 and self._previous > 0:
            fraction = 1.0 - headroom / self._previous
            return max(0.0, self._window_start + fraction * self.window_s - ts)
        # Otherwise wait for the next window, where ``current`` becomes the
        # decaying previous count (``cost <= limit`` is guaranteed).
        if self._current + cost <= self.limit:
            return window_end - ts
        fraction = 1.0 - (self.limit - cost) / self._current
        return window_end + fraction * self.window_s - ts

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        ts, cost = self._check_request(timestamp, cost)
        self._advance(ts)
        self._last_ts = ts

        estimate = self._estimate(ts)
        if estimate + cost <= self.limit + _EPSILON:
            self._current += cost
            remaining = max(0.0, self.limit - estimate - cost)
            return Decision(ts, True, 0.0, remaining)
        remaining = max(0.0, self.limit - estimate)
        return Decision(ts, False, self._retry_after(ts, cost), remaining)


def simulate(limiter: TokenBucket | SlidingWindowCounter, trace: Iterable[float]) -> SimulationResult:
    """Replay request ``trace`` (timestamps, cost 1 each) through ``limiter``.

    The whole trace is validated before any request is applied, so a
    malformed trace leaves the limiter untouched.
    """
    timestamps = [_timestamp(ts) for ts in trace]
    for earlier, later in zip(timestamps, timestamps[1:]):
        if later < earlier:
            raise ValueError("trace timestamps must be non-decreasing")

    decisions = tuple(limiter.request(ts) for ts in timestamps)
    allowed = sum(1 for decision in decisions if decision.allowed)
    rejected = len(decisions) - allowed
    return SimulationResult(
        decisions=decisions,
        total=len(decisions),
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / len(decisions) if decisions else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
