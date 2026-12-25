"""Deterministic rate-limit simulators for API quotas.

Both limiters are driven purely by caller-supplied float timestamps (seconds);
no wall-clock is ever consulted, so a given trace always yields the same
decisions. Invalid parameters and non-monotonic traces raise ``ValueError``
before any state is mutated.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple, Union

# Absorbs float rounding so that retrying exactly after ``retry_after_s`` succeeds.
_EPS = 1e-9


@dataclass(frozen=True)
class Decision:
    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
    decisions: List[Decision]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


def _require_positive(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return float(value)


def _require_timestamp(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"timestamp must be a number, got {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"timestamp must be finite, got {value!r}")
    return float(value)


class TokenBucket:
    """Classic token bucket: refills continuously at ``rate_per_s`` up to ``capacity``."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _require_positive("rate_per_s", rate_per_s)
        self.capacity = _require_positive("capacity", capacity)
        self._tokens = self.capacity
        self._last_ts: Optional[float] = None

    def _check(self, timestamp: float, cost: float) -> Tuple[float, float]:
        ts = _require_timestamp(timestamp)
        cost = _require_positive("cost", cost)
        if cost > self.capacity:
            raise ValueError(f"cost {cost} exceeds capacity {self.capacity}")
        if self._last_ts is not None and ts < self._last_ts:
            raise ValueError(f"timestamp {ts} precedes previous timestamp {self._last_ts}")
        return ts, cost

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        ts, cost = self._check(timestamp, cost)
        if self._last_ts is not None:
            elapsed = ts - self._last_ts
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate_per_s)
        self._last_ts = ts
        if self._tokens + _EPS >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(ts, True, 0.0, self._tokens)
        retry = (cost - self._tokens) / self.rate_per_s
        return Decision(ts, False, retry, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter: weights the previous fixed window by its overlap.

    Windows are aligned to multiples of ``window_s`` starting at ``t = 0``.
    The estimated usage at time ``t`` is
    ``prev_count * (1 - elapsed / window_s) + curr_count``.
    """

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _require_positive("limit", limit)
        self.window_s = _require_positive("window_s", window_s)
        self._window_index: Optional[int] = None
        self._prev_count = 0.0
        self._curr_count = 0.0
        self._last_ts: Optional[float] = None

    def _check(self, timestamp: float, cost: float) -> Tuple[float, float]:
        ts = _require_timestamp(timestamp)
        cost = _require_positive("cost", cost)
        if cost > self.limit:
            raise ValueError(f"cost {cost} exceeds limit {self.limit}")
        if self._last_ts is not None and ts < self._last_ts:
            raise ValueError(f"timestamp {ts} precedes previous timestamp {self._last_ts}")
        return ts, cost

    def _advance(self, ts: float) -> None:
        index = math.floor(ts / self.window_s)
        if self._window_index is None or index - self._window_index > 1:
            self._prev_count = 0.0
            self._curr_count = 0.0
        elif index == self._window_index + 1:
            self._prev_count = self._curr_count
            self._curr_count = 0.0
        self._window_index = index

    def _retry_after(self, elapsed: float, cost: float) -> float:
        prev, curr, w = self._prev_count, self._curr_count, self.window_s
        if prev > 0 and curr + cost <= self.limit:
            needed = w * (1.0 - (self.limit - curr - cost) / prev)
            if needed < w:
                return max(0.0, needed - elapsed)
        # Wait for the next window, where the current count becomes the decaying one.
        next_needed = 0.0
        if curr > self.limit - cost:
            next_needed = w * (1.0 - (self.limit - cost) / curr)
        return (w - elapsed) + next_needed

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        ts, cost = self._check(timestamp, cost)
        self._advance(ts)
        self._last_ts = ts
        elapsed = ts - self._window_index * self.window_s
        weight = 1.0 - elapsed / self.window_s
        estimate = self._prev_count * weight + self._curr_count
        if estimate + cost <= self.limit + _EPS:
            self._curr_count += cost
            remaining = max(0.0, self.limit - estimate - cost)
            return Decision(ts, True, 0.0, remaining)
        remaining = max(0.0, self.limit - estimate)
        return Decision(ts, False, self._retry_after(elapsed, cost), remaining)


Limiter = Union[TokenBucket, SlidingWindowCounter]


def simulate(limiter: Limiter, timestamps: Sequence[float], cost: float = 1.0) -> SimulationResult:
    """Replay a request trace through ``limiter`` and aggregate the decisions.

    The whole trace is validated up front so that a malformed trace leaves the
    limiter untouched.
    """
    checked = [_require_timestamp(ts) for ts in timestamps]
    _require_positive("cost", cost)
    for earlier, later in zip(checked, checked[1:]):
        if later < earlier:
            raise ValueError(f"trace is not monotonic: {later} follows {earlier}")
    decisions = [limiter.request(ts, cost) for ts in checked]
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
