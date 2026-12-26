"""Deterministic rate-limit simulators for API quotas.

Both limiters are driven purely by caller-supplied float timestamps (seconds);
nothing here reads the wall clock, so identical traces always yield identical
decisions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple, Union

# Absorbs float drift such as 0.3 - 0.2 == 0.09999999999999998 so that an
# exactly-due refill is not denied by a rounding error.
_EPS = 1e-9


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

    decisions: Tuple[Decision, ...]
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


class _Limiter:
    def __init__(self) -> None:
        self._last_ts: Optional[float] = None

    def _advance(self, timestamp: float) -> float:
        ts = _require_timestamp(timestamp)
        if self._last_ts is not None and ts < self._last_ts:
            raise ValueError(
                f"timestamps must be non-decreasing: {ts} < {self._last_ts}"
            )
        self._last_ts = ts
        return ts

    def _check_cost(self, cost: float, ceiling: float) -> float:
        cost = _require_positive("cost", cost)
        if cost > ceiling:
            raise ValueError(f"cost {cost} exceeds limiter ceiling {ceiling}")
        return cost

    def allow(self, timestamp: float, cost: float = 1.0) -> Decision:
        raise NotImplementedError


class TokenBucket(_Limiter):
    """Bucket holding up to ``capacity`` tokens, refilled at ``rate_per_s``.

    The bucket starts full, so a burst of up to ``capacity`` requests is
    absorbed immediately.
    """

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        super().__init__()
        self.rate_per_s = _require_positive("rate_per_s", rate_per_s)
        self.capacity = _require_positive("capacity", capacity)
        self._tokens = self.capacity

    def allow(self, timestamp: float, cost: float = 1.0) -> Decision:
        cost = self._check_cost(cost, self.capacity)
        previous = self._last_ts
        ts = self._advance(timestamp)
        if previous is not None:
            refill = (ts - previous) * self.rate_per_s
            self._tokens = min(self.capacity, self._tokens + refill)

        if self._tokens + _EPS >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(ts, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(ts, False, retry_after, self._tokens)


class SlidingWindowCounter(_Limiter):
    """Approximate sliding window allowing ``limit`` units per ``window_s``.

    Windows are aligned to multiples of ``window_s``. The current load is
    estimated as ``prev_count * (1 - elapsed / window_s) + curr_count``.
    """

    def __init__(self, limit: float, window_s: float) -> None:
        super().__init__()
        self.limit = _require_positive("limit", limit)
        self.window_s = _require_positive("window_s", window_s)
        self._window_index: Optional[int] = None
        self._prev_count = 0.0
        self._curr_count = 0.0

    def _roll(self, ts: float) -> None:
        index = math.floor(ts / self.window_s)
        if self._window_index is None:
            self._window_index = index
        elif index == self._window_index + 1:
            self._prev_count = self._curr_count
            self._curr_count = 0.0
        elif index > self._window_index + 1:
            self._prev_count = 0.0
            self._curr_count = 0.0
        self._window_index = index

    def _estimate(self, elapsed: float) -> float:
        weight = 1.0 - elapsed / self.window_s
        return self._prev_count * weight + self._curr_count

    def _retry_after(self, elapsed: float, cost: float) -> float:
        # Within the current window only the previous-window weight decays.
        headroom = self.limit - self._curr_count - cost
        if headroom + _EPS >= 0 and self._prev_count > 0:
            due = self.window_s * (1.0 - headroom / self._prev_count)
            return max(0.0, due - elapsed)
        # Otherwise wait for the next window, where the current count becomes
        # the decaying previous count.
        until_next = self.window_s - elapsed
        headroom = self.limit - cost
        if self._curr_count <= headroom:
            return until_next
        due = self.window_s * (1.0 - headroom / self._curr_count)
        return until_next + due

    def allow(self, timestamp: float, cost: float = 1.0) -> Decision:
        cost = self._check_cost(cost, self.limit)
        ts = self._advance(timestamp)
        self._roll(ts)
        elapsed = ts - self._window_index * self.window_s
        estimate = self._estimate(elapsed)

        if estimate + cost <= self.limit + _EPS:
            self._curr_count += cost
            remaining = max(0.0, self.limit - estimate - cost)
            return Decision(ts, True, 0.0, remaining)
        remaining = max(0.0, self.limit - estimate)
        return Decision(ts, False, self._retry_after(elapsed, cost), remaining)


Request = Union[float, Tuple[float, float]]


def _normalize_trace(trace: Sequence[Request]) -> Tuple[Tuple[float, float], ...]:
    requests = []
    previous: Optional[float] = None
    for item in trace:
        if isinstance(item, tuple):
            if len(item) != 2:
                raise ValueError(f"trace entry must be (timestamp, cost): {item!r}")
            ts, cost = _require_timestamp(item[0]), _require_positive("cost", item[1])
        else:
            ts, cost = _require_timestamp(item), 1.0
        if previous is not None and ts < previous:
            raise ValueError(f"trace timestamps must be non-decreasing: {ts} < {previous}")
        previous = ts
        requests.append((ts, cost))
    return tuple(requests)


def simulate(limiter: _Limiter, trace: Sequence[Request]) -> SimulationResult:
    """Replay ``trace`` through ``limiter`` and collect decisions.

    Each trace entry is a timestamp (cost 1) or a ``(timestamp, cost)`` pair.
    Trace timestamps and costs are validated before any request is applied, so
    a malformed or non-monotonic trace raises ``ValueError`` without mutating
    the limiter. Limiter-specific checks (a cost above the limiter's ceiling,
    or a timestamp earlier than one the limiter already saw) are raised by
    ``allow`` when the offending request is reached.
    """
    requests = _normalize_trace(trace)
    decisions = tuple(limiter.allow(ts, cost) for ts, cost in requests)
    total = len(decisions)
    allowed = sum(1 for d in decisions if d.allowed)
    rejected = total - allowed
    return SimulationResult(
        decisions=decisions,
        total=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / total if total else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
