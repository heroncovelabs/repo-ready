"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven purely by caller-supplied float
timestamps (seconds) so simulations are reproducible and never consult the
wall clock:

* :class:`TokenBucket` refills ``rate`` tokens per second up to ``capacity``;
  a request is allowed when the bucket holds at least its cost.
* :class:`SlidingWindowCounter` approximates a sliding window by weighting the
  previous fixed window's count by how much of it still overlaps the sliding
  window ending at the request time.  Windows are aligned to multiples of
  ``window_s`` from timestamp zero.

Denied requests never consume quota.  Each decision reports ``retry_after_s``,
the minimum wait after which the same request would be allowed (``0.0`` when
allowed), and ``remaining``, the quota left after the decision.

:func:`simulate` replays a trace of timestamps (or ``(timestamp, cost)``
pairs) through a limiter and aggregates rejection statistics.  Invalid
parameters, non-finite or decreasing timestamps, and costs a limiter can never
satisfy all raise ``ValueError`` before any state is changed.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

# Tolerance absorbing float rounding so a request retried exactly after
# ``retry_after_s`` is allowed.
_EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request presented to a limiter."""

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


class Limiter(Protocol):
    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision: ...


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


class TokenBucket:
    """Token bucket holding up to ``capacity`` tokens refilled at ``rate``/s.

    The bucket starts full unless ``initial_tokens`` is given.
    """

    def __init__(self, rate: float, capacity: float, initial_tokens: float | None = None) -> None:
        self.rate = _positive("rate", rate)
        self.capacity = _positive("capacity", capacity)
        if initial_tokens is None:
            tokens = self.capacity
        else:
            if isinstance(initial_tokens, bool) or not isinstance(initial_tokens, (int, float)):
                raise ValueError("initial_tokens must be a number")
            if not math.isfinite(initial_tokens) or not 0 <= initial_tokens <= self.capacity:
                raise ValueError("initial_tokens must be between 0 and capacity")
            tokens = float(initial_tokens)
        self._tokens = tokens
        self._last: float | None = None

    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        now = _timestamp(timestamp)
        cost = _positive("cost", cost)
        if cost > self.capacity:
            raise ValueError("cost exceeds capacity and can never be allowed")
        if self._last is not None and now < self._last:
            raise ValueError("timestamps must be non-decreasing")

        if self._last is not None:
            elapsed = now - self._last
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate)
        self._last = now

        if self._tokens + _EPSILON >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(now, cost, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate
        return Decision(now, cost, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter allowing ``limit`` units per ``window_s`` seconds."""

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        self._window_index: int | None = None
        self._current = 0.0
        self._previous = 0.0
        self._last: float | None = None

    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        now = _timestamp(timestamp)
        cost = _positive("cost", cost)
        if cost > self.limit:
            raise ValueError("cost exceeds limit and can never be allowed")
        if self._last is not None and now < self._last:
            raise ValueError("timestamps must be non-decreasing")
        self._last = now
        self._advance(now)

        estimate = self._estimate(now)
        if estimate + cost <= self.limit + _EPSILON:
            self._current += cost
            remaining = max(0.0, self.limit - estimate - cost)
            return Decision(now, cost, True, 0.0, remaining)
        remaining = max(0.0, self.limit - estimate)
        return Decision(now, cost, False, self._retry_after(now, cost), remaining)

    def _advance(self, now: float) -> None:
        index = math.floor(now / self.window_s)
        if self._window_index is None or index > self._window_index + 1:
            self._previous = 0.0
            self._current = 0.0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0.0
        self._window_index = index

    def _elapsed_fraction(self, now: float) -> float:
        assert self._window_index is not None
        start = self._window_index * self.window_s
        return min(1.0, max(0.0, (now - start) / self.window_s))

    def _estimate(self, now: float) -> float:
        return self._previous * (1.0 - self._elapsed_fraction(now)) + self._current

    def _retry_after(self, now: float, cost: float) -> float:
        elapsed = self._elapsed_fraction(now) * self.window_s
        room = self.limit - self._current - cost
        if room >= 0:
            # The previous window's weight decays enough within this window.
            needed_fraction = 1.0 - room / self._previous
            return max(0.0, needed_fraction * self.window_s - elapsed)
        # Wait for the next window, where the current count becomes "previous".
        until_next = self.window_s - elapsed
        room_next = self.limit - cost
        if self._current <= room_next:
            return until_next
        return until_next + (1.0 - room_next / self._current) * self.window_s


def _normalize_trace(trace: Iterable[float | tuple[float, float]]) -> list[tuple[float, float]]:
    requests: list[tuple[float, float]] = []
    previous: float | None = None
    for item in trace:
        if isinstance(item, tuple):
            if len(item) != 2:
                raise ValueError("trace entries must be timestamps or (timestamp, cost) pairs")
            timestamp, cost = _timestamp(item[0]), _positive("cost", item[1])
        else:
            timestamp, cost = _timestamp(item), 1.0
        if previous is not None and timestamp < previous:
            raise ValueError("trace timestamps must be non-decreasing")
        previous = timestamp
        requests.append((timestamp, cost))
    return requests


def simulate(limiter: Limiter, trace: Iterable[float | tuple[float, float]]) -> SimulationResult:
    """Replay ``trace`` through ``limiter`` and aggregate the decisions.

    Trace entries and their ordering are validated before the limiter is
    touched, so a malformed or decreasing trace leaves the limiter unchanged.
    """
    requests = _normalize_trace(trace)
    decisions = tuple(limiter.acquire(timestamp, cost) for timestamp, cost in requests)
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
