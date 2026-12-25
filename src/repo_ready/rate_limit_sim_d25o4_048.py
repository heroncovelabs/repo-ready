"""Deterministic rate-limit simulators for API quotas.

Two classic limiters are provided, both driven purely by explicit float
timestamps (seconds) supplied by the caller, so results are reproducible and
never depend on the wall clock:

* :class:`TokenBucket` holds up to ``capacity`` tokens and refills
  continuously at ``rate_per_s``.  A request consuming ``cost`` tokens is
  allowed when enough tokens are available, which lets bursts up to
  ``capacity`` through at once.
* :class:`SlidingWindowCounter` approximates a sliding window of length
  ``window_s`` by weighting the previous fixed window's count by the fraction
  of it still overlapping the sliding window, plus the current window's count.
  Fixed windows are aligned to multiples of ``window_s`` starting at ``0.0``.

:func:`simulate` replays a request trace through a limiter and returns the
per-request :class:`Decision` list together with aggregate rejection stats.

All invalid input (non-positive rates or capacities, non-finite numbers,
costs larger than the limiter can ever admit, or timestamps that go
backwards) fails closed with ``ValueError`` before any state is changed.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol, Union

# Absolute tolerance absorbing float rounding so that a request retried exactly
# ``retry_after_s`` later is admitted.
_EPSILON = 1e-9

TraceItem = Union[float, tuple[float, float]]


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``retry_after_s`` is ``0.0`` for allowed requests; for denied requests it
    is the shortest wait after which the same request would be allowed,
    assuming no other traffic.  ``remaining`` is the capacity left after the
    decision (tokens for a bucket, request slots for a window counter).
    """

    timestamp: float
    cost: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationStats:
    """Aggregate counts over a simulated trace."""

    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions plus aggregate stats for a trace."""

    decisions: tuple[Decision, ...]
    stats: SimulationStats


class Limiter(Protocol):
    """Interface shared by the simulated limiters."""

    def validate_request(self, now: float, cost: float) -> None: ...

    def request(self, now: float, cost: float = 1.0) -> Decision: ...


class TokenBucket:
    """Token bucket that starts full and refills at ``rate_per_s``."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _positive("rate_per_s", rate_per_s)
        self.capacity = _positive("capacity", capacity)
        self._tokens = self.capacity
        self._last: float | None = None

    @property
    def tokens(self) -> float:
        """Tokens available as of the last processed timestamp."""
        return self._tokens

    def validate_request(self, now: float, cost: float) -> None:
        """Raise ``ValueError`` if ``request(now, cost)`` would be invalid."""
        _check_time("now", now, self._last)
        _check_cost(cost, self.capacity)

    def request(self, now: float, cost: float = 1.0) -> Decision:
        """Try to consume ``cost`` tokens at time ``now``."""
        self.validate_request(now, cost)
        if self._last is not None:
            refill = (now - self._last) * self.rate_per_s
            self._tokens = min(self.capacity, self._tokens + refill)
        self._last = now

        if self._tokens + _EPSILON >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(now, cost, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(now, cost, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter allowing ``limit`` units per ``window_s``."""

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        self._window_index: int | None = None
        self._previous = 0.0
        self._current = 0.0
        self._last: float | None = None

    def validate_request(self, now: float, cost: float) -> None:
        """Raise ``ValueError`` if ``request(now, cost)`` would be invalid."""
        _check_time("now", now, self._last)
        _check_cost(cost, self.limit)

    def request(self, now: float, cost: float = 1.0) -> Decision:
        """Try to count ``cost`` units against the window at time ``now``."""
        self.validate_request(now, cost)
        self._advance(now)
        self._last = now

        elapsed = now - self._window_index * self.window_s
        used = self._estimate(self._previous, self._current, elapsed)
        if used + cost <= self.limit + _EPSILON:
            self._current += cost
            remaining = max(0.0, self.limit - used - cost)
            return Decision(now, cost, True, 0.0, remaining)
        retry_after = self._retry_after(elapsed, cost)
        return Decision(now, cost, False, retry_after, max(0.0, self.limit - used))

    def _advance(self, now: float) -> None:
        index = math.floor(now / self.window_s)
        if self._window_index is None or index > self._window_index + 1:
            self._previous = 0.0
            self._current = 0.0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0.0
        self._window_index = index

    def _estimate(self, previous: float, current: float, elapsed: float) -> float:
        overlap = max(0.0, 1.0 - elapsed / self.window_s)
        return previous * overlap + current

    def _retry_after(self, elapsed: float, cost: float) -> float:
        # Within the current window only the previous count decays; solve
        # previous * (1 - t / window) + current + cost <= limit for t.
        budget = self.limit - self._current - cost
        if budget >= 0.0 and self._previous > 0.0:
            target = self.window_s * (1.0 - budget / self._previous)
            return max(0.0, target - elapsed)
        # Otherwise wait for the next window, where the current count becomes
        # the decaying previous count.
        wait = self.window_s - elapsed
        budget = self.limit - cost
        if self._current > budget:
            wait += self.window_s * (1.0 - budget / self._current)
        return wait


def simulate(limiter: Limiter, trace: Iterable[TraceItem]) -> SimulationResult:
    """Replay ``trace`` through ``limiter`` and collect decisions and stats.

    Each trace item is either a timestamp (cost ``1.0``) or a
    ``(timestamp, cost)`` pair.  Timestamps must be non-decreasing.  The whole
    trace is validated before the limiter is touched, so an invalid trace
    raises ``ValueError`` without consuming any quota.
    """
    requests = [_parse_item(item) for item in trace]
    previous: float | None = None
    for index, (timestamp, cost) in enumerate(requests):
        _check_time(f"trace[{index}] timestamp", timestamp, previous)
        limiter.validate_request(timestamp, cost)
        previous = timestamp

    decisions = tuple(limiter.request(timestamp, cost) for timestamp, cost in requests)
    allowed = sum(1 for decision in decisions if decision.allowed)
    total = len(decisions)
    rejected = total - allowed
    stats = SimulationStats(
        total=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / total if total else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
    return SimulationResult(decisions, stats)


def _parse_item(item: TraceItem) -> tuple[float, float]:
    if isinstance(item, tuple):
        if len(item) != 2:
            raise ValueError("trace item must be a timestamp or (timestamp, cost) pair")
        return _finite("timestamp", item[0]), _finite("cost", item[1])
    return _finite("timestamp", item), 1.0


def _finite(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _positive(name: str, value: object) -> float:
    number = _finite(name, value)
    if number <= 0.0:
        raise ValueError(f"{name} must be positive")
    return number


def _check_time(name: str, now: object, last: float | None) -> None:
    timestamp = _finite(name, now)
    if last is not None and timestamp < last:
        raise ValueError(f"{name} must not go backwards")


def _check_cost(cost: object, maximum: float) -> None:
    amount = _positive("cost", cost)
    if amount > maximum:
        raise ValueError("cost exceeds limiter capacity and can never be allowed")
