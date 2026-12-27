"""Deterministic rate-limit simulators for API quotas.

Two classic limiters are provided, both driven purely by explicit float
timestamps (seconds) supplied by the caller, so results are reproducible and
never depend on the wall clock:

* :class:`TokenBucket` refills ``rate_per_s`` tokens per second up to
  ``capacity`` and lets bursts drain the stored tokens.
* :class:`SlidingWindowCounter` approximates a sliding window by weighting the
  previous fixed window's count by how much of it still overlaps the window
  ending at the current timestamp.

:func:`simulate` replays a request trace against a limiter and returns
per-request decisions plus aggregate rejection statistics.

Validation fails closed: non-positive or non-finite rates, capacities, limits,
windows and costs, as well as timestamps that go backwards, raise
``ValueError`` before any limiter state is changed.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol, Union

# Tolerance absorbing float rounding in refill/window arithmetic, so that e.g.
# ``(0.3 - 0.2) * 10`` still yields a full token.
_EPSILON = 1e-9

TraceItem = Union[float, tuple[float, float]]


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
    """Per-request decisions and aggregate rejection statistics for a trace."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


class Limiter(Protocol):
    def request(self, timestamp: float, cost: float = 1.0) -> Decision: ...


def _positive(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return number


def _timestamp(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("timestamp must be finite")
    return number


class _MonotonicClock:
    """Tracks the last seen timestamp and rejects ones that go backwards."""

    def __init__(self) -> None:
        self._last: float | None = None

    def check(self, timestamp: object) -> float:
        now = _timestamp(timestamp)
        if self._last is not None and now < self._last:
            raise ValueError("timestamps must be non-decreasing")
        return now

    def advance(self, now: float) -> float:
        """Record ``now`` and return seconds elapsed since the previous call."""
        elapsed = 0.0 if self._last is None else now - self._last
        self._last = now
        return elapsed


class TokenBucket:
    """Token bucket holding at most ``capacity`` tokens, refilled continuously.

    The bucket starts full unless ``initial_tokens`` is given.
    """

    def __init__(
        self,
        rate_per_s: float,
        capacity: float,
        initial_tokens: float | None = None,
    ) -> None:
        self.rate_per_s = _positive("rate_per_s", rate_per_s)
        self.capacity = _positive("capacity", capacity)
        if initial_tokens is None:
            tokens = self.capacity
        else:
            if isinstance(initial_tokens, bool) or not isinstance(initial_tokens, (int, float)):
                raise ValueError("initial_tokens must be a number")
            tokens = float(initial_tokens)
            if not 0 <= tokens <= self.capacity:
                raise ValueError("initial_tokens must be between 0 and capacity")
        self._tokens = tokens
        self._clock = _MonotonicClock()

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        now = self._clock.check(timestamp)
        cost = _positive("cost", cost)
        if cost > self.capacity:
            raise ValueError("cost must not exceed capacity")

        elapsed = self._clock.advance(now)
        self._tokens = min(self.capacity, self._tokens + elapsed * self.rate_per_s)

        if self._tokens + _EPSILON >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(now, cost, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(now, cost, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter allowing ``limit`` units per ``window_s`` seconds.

    Windows are aligned to multiples of ``window_s``.  The estimated usage at
    time ``t`` is ``previous * (1 - elapsed / window_s) + current`` where
    ``elapsed`` is the time since the current window started.  Denied requests
    are not counted.
    """

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        self._clock = _MonotonicClock()
        self._window_index: int | None = None
        self._previous = 0.0
        self._current = 0.0

    def _roll(self, now: float) -> None:
        index = math.floor(now / self.window_s)
        if self._window_index is None or index - self._window_index > 1:
            self._previous = 0.0
            self._current = 0.0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0.0
        self._window_index = index

    def _previous_weight(self, now: float) -> float:
        start = self._window_index * self.window_s
        return max(0.0, 1.0 - (now - start) / self.window_s)

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        now = self._clock.check(timestamp)
        cost = _positive("cost", cost)
        if cost > self.limit:
            raise ValueError("cost must not exceed limit")
        self._clock.advance(now)
        self._roll(now)

        estimated = self._previous * self._previous_weight(now) + self._current
        if estimated + cost <= self.limit + _EPSILON:
            self._current += cost
            remaining = max(0.0, self.limit - estimated - cost)
            return Decision(now, cost, True, 0.0, remaining)
        remaining = max(0.0, self.limit - estimated)
        return Decision(now, cost, False, self._retry_after(now, cost), remaining)

    def _retry_after(self, now: float, cost: float) -> float:
        start = self._window_index * self.window_s
        if self._current + cost <= self.limit:
            # Still fits in this window once enough of the previous one decays.
            needed_weight = (self.limit - self._current - cost) / self._previous
            allowed_at = start + self.window_s * (1.0 - needed_weight)
        else:
            # Must wait for the next window, where today's count becomes the
            # decaying previous count.
            next_start = start + self.window_s
            needed_weight = (self.limit - cost) / self._current
            allowed_at = next_start + self.window_s * max(0.0, 1.0 - needed_weight)
        return max(0.0, allowed_at - now)


def _normalize_trace(trace: Iterable[TraceItem]) -> list[tuple[float, float]]:
    items: list[tuple[float, float]] = []
    last: float | None = None
    for item in trace:
        if isinstance(item, tuple):
            if len(item) != 2:
                raise ValueError("trace entries must be timestamps or (timestamp, cost) pairs")
            timestamp, cost = _timestamp(item[0]), _positive("cost", item[1])
        else:
            timestamp, cost = _timestamp(item), 1.0
        if last is not None and timestamp < last:
            raise ValueError("trace timestamps must be non-decreasing")
        last = timestamp
        items.append((timestamp, cost))
    return items


def simulate(limiter: Limiter, trace: Iterable[TraceItem]) -> SimulationResult:
    """Replay ``trace`` against ``limiter`` and collect decisions and stats.

    Each trace entry is either a timestamp (cost 1) or a ``(timestamp, cost)``
    pair.  Trace timestamps and costs are validated before any request is
    applied, so a malformed or non-monotonic trace raises ``ValueError``
    without mutating the limiter.
    """
    decisions = tuple(limiter.request(timestamp, cost) for timestamp, cost in _normalize_trace(trace))
    total = len(decisions)
    allowed = sum(1 for decision in decisions if decision.allowed)
    rejected = total - allowed
    return SimulationResult(
        decisions=decisions,
        total=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / total if total else 0.0,
        max_retry_after_s=max((decision.retry_after_s for decision in decisions), default=0.0),
    )
