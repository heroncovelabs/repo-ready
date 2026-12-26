"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven purely by explicit float timestamps in
seconds (no wall-clock calls):

* :class:`TokenBucket` holds up to ``capacity`` tokens and refills continuously
  at ``refill_rate_per_s``.  A request costing ``cost`` tokens is allowed when
  that many tokens are available.
* :class:`SlidingWindowCounter` approximates a sliding window by weighting the
  previous fixed window's count by the fraction of it still covered by the
  sliding window, plus the current window's count.  A request is allowed when
  that estimate plus ``cost`` stays within ``limit``.

Each call to ``acquire`` returns a :class:`Decision` with the allow/deny
outcome, the seconds to wait before an identical request would be allowed
(``retry_after_s``) and the remaining quota.  Denied requests consume nothing.

:func:`simulate` replays a trace of timestamps (or ``(timestamp, cost)``
pairs) through a limiter and aggregates rejection statistics.  Invalid
parameters and non-monotonic or non-finite traces raise :class:`ValueError`
before any limiter state is changed.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

# Absorbs float rounding so that retrying exactly ``retry_after_s`` later is
# allowed rather than denied by a last-bit error.
_EPSILON = 1e-9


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
    """Per-request decisions and aggregate rejection statistics of a trace."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


def _require_positive(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return float(value)


def _require_timestamp(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    if not math.isfinite(value):
        raise ValueError("timestamp must be finite")
    return float(value)


class _Limiter:
    """Shared timestamp and cost validation for the limiters."""

    def __init__(self, max_cost: float) -> None:
        self._max_cost = max_cost
        self._last_ts: float | None = None

    def _check_request(self, timestamp: object, cost: object) -> tuple[float, float]:
        ts = _require_timestamp(timestamp)
        amount = _require_positive("cost", cost)
        if amount > self._max_cost:
            raise ValueError("cost exceeds limiter capacity and can never be allowed")
        if self._last_ts is not None and ts < self._last_ts:
            raise ValueError("timestamps must be non-decreasing")
        return ts, amount

    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        raise NotImplementedError


class TokenBucket(_Limiter):
    """Token bucket that starts full and refills continuously."""

    def __init__(self, capacity: float, refill_rate_per_s: float) -> None:
        self.capacity = _require_positive("capacity", capacity)
        self.refill_rate_per_s = _require_positive("refill_rate_per_s", refill_rate_per_s)
        super().__init__(self.capacity)
        self._tokens = self.capacity

    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        ts, amount = self._check_request(timestamp, cost)
        if self._last_ts is not None:
            refill = (ts - self._last_ts) * self.refill_rate_per_s
            self._tokens = min(self.capacity, self._tokens + refill)
        self._last_ts = ts

        if self._tokens + _EPSILON >= amount:
            self._tokens = max(0.0, self._tokens - amount)
            return Decision(ts, amount, True, 0.0, self._tokens)
        retry_after = (amount - self._tokens) / self.refill_rate_per_s
        return Decision(ts, amount, False, retry_after, self._tokens)


class SlidingWindowCounter(_Limiter):
    """Sliding-window counter over fixed windows aligned to multiples of ``window_s``."""

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _require_positive("limit", limit)
        self.window_s = _require_positive("window_s", window_s)
        super().__init__(self.limit)
        self._window_index: int | None = None
        self._current = 0.0
        self._previous = 0.0

    def _advance(self, ts: float) -> None:
        index = math.floor(ts / self.window_s)
        if self._window_index is None or index - self._window_index > 1:
            self._previous = 0.0
            self._current = 0.0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0.0
        self._window_index = index

    def _estimate(self, elapsed: float) -> float:
        weight = 1.0 - elapsed / self.window_s
        return self._previous * weight + self._current

    def _retry_after(self, elapsed: float, amount: float) -> float:
        # Waiting inside the current window only decays the previous window.
        headroom = self.limit - self._current - amount
        if headroom >= 0 and self._previous > 0:
            needed_elapsed = self.window_s * (1.0 - headroom / self._previous)
            return max(0.0, needed_elapsed - elapsed)
        # Otherwise (current + cost > limit, so current > 0) wait into the next
        # window, where the current count becomes the decaying previous one.
        until_next = self.window_s - elapsed
        needed_elapsed = self.window_s * (1.0 - (self.limit - amount) / self._current)
        return until_next + max(0.0, needed_elapsed)

    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        ts, amount = self._check_request(timestamp, cost)
        self._advance(ts)
        self._last_ts = ts
        elapsed = ts - self._window_index * self.window_s
        estimate = self._estimate(elapsed)

        if estimate + amount <= self.limit + _EPSILON:
            self._current += amount
            remaining = max(0.0, self.limit - estimate - amount)
            return Decision(ts, amount, True, 0.0, remaining)
        remaining = max(0.0, self.limit - estimate)
        return Decision(ts, amount, False, self._retry_after(elapsed, amount), remaining)


def _normalize_trace(trace: Iterable[object]) -> list[tuple[float, float]]:
    requests: list[tuple[float, float]] = []
    for item in trace:
        if isinstance(item, tuple):
            if len(item) != 2:
                raise ValueError("trace entries must be timestamps or (timestamp, cost) pairs")
            ts, cost = _require_timestamp(item[0]), _require_positive("cost", item[1])
        else:
            ts, cost = _require_timestamp(item), 1.0
        if requests and ts < requests[-1][0]:
            raise ValueError("trace timestamps must be non-decreasing")
        requests.append((ts, cost))
    return requests


def simulate(limiter: _Limiter, trace: Iterable[object]) -> SimulationResult:
    """Replay ``trace`` through ``limiter`` and aggregate the decisions.

    ``trace`` entries are timestamps (cost 1) or ``(timestamp, cost)`` tuples.
    The whole trace is validated before the limiter is touched.
    """
    requests = _normalize_trace(trace)
    for ts, cost in requests:
        limiter._check_request(ts, cost)
    decisions = tuple(limiter.acquire(ts, cost) for ts, cost in requests)
    allowed = sum(1 for d in decisions if d.allowed)
    rejected = len(decisions) - allowed
    return SimulationResult(
        decisions=decisions,
        total=len(decisions),
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / len(decisions) if decisions else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
