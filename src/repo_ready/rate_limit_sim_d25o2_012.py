"""Deterministic token-bucket and sliding-window-counter rate-limit simulators.

Both limiters are driven purely by explicit float timestamps (seconds) supplied
by the caller; no wall clock is ever read, so identical traces always produce
identical decisions.

``TokenBucket`` starts full with ``capacity`` tokens and refills continuously at
``refill_rate_per_s``.  ``SlidingWindowCounter`` approximates a rolling window of
``window_s`` seconds by weighting the previous fixed window's count by how much
of it still overlaps the rolling window.

Every decision reports whether the request was allowed, the ``retry_after_s``
until an identical request would succeed (``0.0`` when allowed) and the
remaining quota afterwards.  ``simulate`` replays a whole trace and adds
aggregate rejection statistics.  Invalid parameters and timestamps that move
backwards fail closed with ``ValueError`` before any state is changed.  Only the
standard library is used.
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

# Tolerance absorbing float rounding so that retrying exactly after
# ``retry_after_s`` is allowed.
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
    denied: int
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
    """Shared timestamp and cost validation."""

    def __init__(self) -> None:
        self._last_ts: float | None = None

    @property
    def last_timestamp(self) -> float | None:
        return self._last_ts

    def _check_timestamp(self, timestamp: float) -> float:
        ts = _require_timestamp(timestamp)
        if self._last_ts is not None and ts < self._last_ts:
            raise ValueError(f"timestamp {ts} precedes previous timestamp {self._last_ts}")
        return ts

    def _check_cost(self, cost: float, ceiling: float) -> float:
        cost = _require_positive("cost", cost)
        if cost > ceiling:
            raise ValueError(f"cost {cost} exceeds limiter capacity {ceiling}")
        return cost

    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        raise NotImplementedError


class TokenBucket(_Limiter):
    """Token bucket holding up to ``capacity`` tokens, refilled continuously."""

    def __init__(self, capacity: float, refill_rate_per_s: float) -> None:
        super().__init__()
        self.capacity = _require_positive("capacity", capacity)
        self.refill_rate_per_s = _require_positive("refill_rate_per_s", refill_rate_per_s)
        self._tokens = self.capacity

    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        ts = self._check_timestamp(timestamp)
        cost = self._check_cost(cost, self.capacity)
        if self._last_ts is not None:
            elapsed = ts - self._last_ts
            self._tokens = min(self.capacity, self._tokens + elapsed * self.refill_rate_per_s)
        self._last_ts = ts

        if self._tokens + _EPSILON >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(ts, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.refill_rate_per_s
        return Decision(ts, False, retry_after, self._tokens)


class SlidingWindowCounter(_Limiter):
    """Sliding-window counter allowing ``limit`` units per rolling ``window_s``.

    Fixed windows are aligned to multiples of ``window_s`` starting at zero.
    The estimated usage at time ``t`` is
    ``previous * (1 - elapsed_fraction) + current``.
    """

    def __init__(self, limit: float, window_s: float) -> None:
        super().__init__()
        self.limit = _require_positive("limit", limit)
        self.window_s = _require_positive("window_s", window_s)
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
        fraction = ts / self.window_s - self._window_index
        return self._previous * (1.0 - fraction) + self._current

    def _retry_after(self, ts: float, cost: float) -> float:
        budget = self.limit - cost
        window_start = self._window_index * self.window_s
        if self._current <= budget:
            # The previous window's weight decays enough within this window.
            fraction = 1.0 - (budget - self._current) / self._previous
            target = window_start + fraction * self.window_s
        else:
            # Wait for the next window, where the current count becomes the
            # decaying previous count.
            fraction = max(0.0, 1.0 - budget / self._current)
            target = window_start + (1.0 + fraction) * self.window_s
        return max(0.0, target - ts)

    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        ts = self._check_timestamp(timestamp)
        cost = self._check_cost(cost, self.limit)
        self._advance(ts)
        self._last_ts = ts

        estimate = self._estimate(ts)
        if estimate + cost <= self.limit + _EPSILON:
            self._current += cost
            return Decision(ts, True, 0.0, max(0.0, self.limit - estimate - cost))
        return Decision(ts, False, self._retry_after(ts, cost), max(0.0, self.limit - estimate))


def simulate(limiter: _Limiter, trace: Iterable[float], cost: float = 1.0) -> SimulationResult:
    """Replay ``trace`` timestamps through ``limiter`` and summarise the outcome.

    The whole trace is validated (finite, non-decreasing and not earlier than
    the limiter's last timestamp) before any request is applied.
    """
    timestamps = [_require_timestamp(ts) for ts in trace]
    previous = limiter.last_timestamp
    for ts in timestamps:
        if previous is not None and ts < previous:
            raise ValueError(f"trace is not monotonic: {ts} follows {previous}")
        previous = ts

    decisions = tuple(limiter.acquire(ts, cost) for ts in timestamps)
    total = len(decisions)
    allowed = sum(1 for d in decisions if d.allowed)
    denied = total - allowed
    return SimulationResult(
        decisions=decisions,
        total=total,
        allowed=allowed,
        denied=denied,
        rejection_rate=denied / total if total else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
