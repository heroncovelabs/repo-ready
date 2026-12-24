"""Deterministic rate-limit simulators for API quotas.

Both limiters are driven entirely by caller-supplied float timestamps (seconds);
nothing reads the wall clock. Invalid parameters, non-finite values, non-monotonic
timestamps and costs that can never be admitted raise ``ValueError`` before any
state is mutated (fail-closed).

- :class:`TokenBucket` refills continuously at ``rate_per_s`` up to ``capacity``.
- :class:`SlidingWindowCounter` approximates a sliding window of ``window_s``
  seconds using the previous and current fixed windows, weighted by overlap.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence, Union

__all__ = [
    "Decision",
    "RateLimitStats",
    "SimulationResult",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate",
]

_EPS = 1e-12

TraceItem = Union[float, int, tuple[float, float]]


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request."""

    time_s: float
    cost: float
    allowed: bool
    retry_after_s: float
    remaining_tokens: float


@dataclass(frozen=True)
class RateLimitStats:
    """Aggregate rejection statistics for a simulated trace."""

    total: int
    allowed: int
    denied: int
    rejection_rate: float


@dataclass(frozen=True)
class SimulationResult:
    decisions: tuple[Decision, ...]
    stats: RateLimitStats


def _finite(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return result


def _positive(name: str, value: object) -> float:
    result = _finite(name, value)
    if result <= 0.0:
        raise ValueError(f"{name} must be > 0, got {value!r}")
    return result


def _timestamp(name: str, value: object, last: float | None) -> float:
    result = _finite(name, value)
    if last is not None and result < last:
        raise ValueError(f"{name} must be monotonic: {result!r} < previous {last!r}")
    return result


def _cost(value: object, limit: float) -> float:
    cost = _positive("cost", value)
    if cost > limit:
        raise ValueError(f"cost {cost!r} exceeds limit {limit!r}; it can never be admitted")
    return cost


class TokenBucket:
    """Token bucket with continuous refill driven by explicit timestamps."""

    def __init__(
        self,
        rate_per_s: float,
        capacity: float,
        *,
        initial_tokens: float | None = None,
        start_time: float = 0.0,
    ) -> None:
        self.rate_per_s = _positive("rate_per_s", rate_per_s)
        self.capacity = _positive("capacity", capacity)
        if initial_tokens is None:
            initial = self.capacity
        else:
            initial = _finite("initial_tokens", initial_tokens)
            if initial < 0.0 or initial > self.capacity:
                raise ValueError(
                    f"initial_tokens must be within [0, capacity], got {initial_tokens!r}"
                )
        self._tokens = initial
        self._last: float = _finite("start_time", start_time)

    @property
    def tokens(self) -> float:
        return self._tokens

    @property
    def last_time(self) -> float:
        return self._last

    def try_acquire(self, now: float, cost: float = 1.0) -> Decision:
        """Refill up to ``now`` then admit or deny ``cost`` tokens."""
        now = _timestamp("now", now, self._last)
        cost = _cost(cost, self.capacity)
        tokens = min(self.capacity, self._tokens + (now - self._last) * self.rate_per_s)
        self._last = now
        if tokens + _EPS >= cost:
            tokens = max(0.0, tokens - cost)
            self._tokens = tokens
            return Decision(now, cost, True, 0.0, tokens)
        self._tokens = tokens
        retry = (cost - tokens) / self.rate_per_s
        return Decision(now, cost, False, retry, tokens)


class SlidingWindowCounter:
    """Sliding-window counter: ``limit`` units per ``window_s`` seconds.

    The admitted load at time ``t`` is estimated as
    ``previous_window * (1 - elapsed_fraction) + current_window``.
    """

    def __init__(self, limit: int, window_s: float) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError(f"limit must be an int, got {limit!r}")
        if limit < 1:
            raise ValueError(f"limit must be >= 1, got {limit!r}")
        self.limit = float(limit)
        self.window_s = _positive("window_s", window_s)
        self._index = 0
        self._prev = 0.0
        self._curr = 0.0
        self._last: float = -math.inf

    @property
    def last_time(self) -> float:
        return self._last

    def _roll(self, now: float) -> None:
        index = math.floor(now / self.window_s)
        if index > self._index:
            self._prev = self._curr if index == self._index + 1 else 0.0
            self._curr = 0.0
            self._index = index

    def _elapsed_fraction(self, now: float) -> float:
        start = self._index * self.window_s
        return min(1.0, max(0.0, (now - start) / self.window_s))

    def _estimate(self, now: float) -> float:
        frac = self._elapsed_fraction(now)
        return self._prev * (1.0 - frac) + self._curr

    def _retry_after(self, now: float, cost: float) -> float:
        frac = self._elapsed_fraction(now)
        # Still inside the current window: the estimate only falls as the
        # previous window's weight decays.
        if self._prev > 0.0 and self._curr + cost <= self.limit:
            needed = 1.0 - (self.limit - self._curr - cost) / self._prev
            if needed < 1.0:
                return max(0.0, (needed - frac)) * self.window_s
        # Otherwise wait for the next window, where the current count becomes
        # the previous window's count.
        boundary = (self._index + 1) * self.window_s - now
        frac_next = 0.0
        if self._curr > 0.0:
            frac_next = max(0.0, 1.0 - (self.limit - cost) / self._curr)
        return max(0.0, boundary) + frac_next * self.window_s

    def try_acquire(self, now: float, cost: float = 1.0) -> Decision:
        now = _timestamp("now", now, self._last)
        cost = _cost(cost, self.limit)
        self._roll(now)
        self._last = now
        estimate = self._estimate(now)
        if estimate + cost <= self.limit + _EPS:
            self._curr += cost
            remaining = max(0.0, self.limit - (estimate + cost))
            return Decision(now, cost, True, 0.0, remaining)
        remaining = max(0.0, self.limit - estimate)
        return Decision(now, cost, False, self._retry_after(now, cost), remaining)


def _normalize(trace: Iterable[TraceItem]) -> list[tuple[float, float]]:
    events: list[tuple[float, float]] = []
    last: float | None = None
    for index, item in enumerate(trace):
        if isinstance(item, tuple):
            if len(item) != 2:
                raise ValueError(f"trace[{index}] must be a timestamp or (timestamp, cost)")
            raw_t, raw_cost = item
        else:
            raw_t, raw_cost = item, 1.0
        t = _timestamp(f"trace[{index}] time", raw_t, last)
        last = t
        events.append((t, _finite(f"trace[{index}] cost", raw_cost)))
    return events


def simulate(limiter: Union[TokenBucket, SlidingWindowCounter], trace: Sequence[TraceItem]) -> SimulationResult:
    """Replay a bursty trace through ``limiter`` and collect decisions and stats.

    ``trace`` items are either timestamps (cost 1) or ``(timestamp, cost)`` pairs.
    The whole trace is validated (finite, non-decreasing timestamps, positive
    costs) before the limiter is touched.
    """
    events = _normalize(trace)
    ceiling = limiter.capacity if isinstance(limiter, TokenBucket) else limiter.limit
    for t, cost in events:
        _cost(cost, ceiling)
        if t < limiter.last_time:
            raise ValueError(f"trace time {t!r} precedes limiter time {limiter.last_time!r}")
    decisions = tuple(limiter.try_acquire(t, cost) for t, cost in events)
    total = len(decisions)
    denied = sum(1 for d in decisions if not d.allowed)
    allowed = total - denied
    rate = denied / total if total else 0.0
    return SimulationResult(decisions, RateLimitStats(total, allowed, denied, rate))
