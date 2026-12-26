"""Deterministic rate-limit simulators for API quotas.

Two classic limiters are provided, both driven purely by explicit float
timestamps (seconds) supplied by the caller, so results never depend on the
wall clock:

* :class:`TokenBucket` refills ``rate_per_s`` tokens per second up to
  ``capacity``; a request is allowed when enough tokens are available.
* :class:`SlidingWindowCounter` approximates a sliding window by weighting
  the previous fixed window's count by how much of it still overlaps the
  sliding window ending at the request time.  Windows are aligned to
  multiples of ``window_s`` starting at timestamp ``0``.

:func:`simulate` replays a request trace against a limiter and returns the
per-request decisions together with aggregate rejection statistics.

All inputs are validated fail-closed: non-positive or non-finite rates,
capacities, windows and costs, and timestamps that go backwards, raise
``ValueError``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request.

    ``retry_after_s`` is ``0.0`` for allowed requests; for denied requests it
    is the shortest wait after which the same request would be allowed,
    assuming no other requests arrive in between.  ``remaining`` is the
    quota left after the decision (tokens for a bucket, request budget for a
    sliding window).
    """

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
    denied: int
    rejection_rate: float
    max_retry_after_s: float


class Limiter(Protocol):
    def request(self, timestamp: float, cost: float = 1.0) -> Decision: ...


def _positive(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return value


def _timestamp(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("timestamp must be finite")
    return value


class TokenBucket:
    """Token bucket holding up to ``capacity`` tokens, refilled continuously.

    The bucket starts full unless ``initial_tokens`` is given.
    """

    def __init__(self, rate_per_s: float, capacity: float, initial_tokens: float | None = None) -> None:
        self.rate_per_s = _positive("rate_per_s", rate_per_s)
        self.capacity = _positive("capacity", capacity)
        if initial_tokens is None:
            tokens = self.capacity
        else:
            if isinstance(initial_tokens, bool) or not isinstance(initial_tokens, (int, float)):
                raise ValueError("initial_tokens must be a number")
            tokens = float(initial_tokens)
            if not math.isfinite(tokens) or not 0 <= tokens <= self.capacity:
                raise ValueError("initial_tokens must be between 0 and capacity")
        self._tokens = tokens
        self._last: float | None = None

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        now = _timestamp(timestamp)
        cost = _positive("cost", cost)
        if cost > self.capacity:
            raise ValueError("cost exceeds capacity and can never be allowed")
        if self._last is not None:
            if now < self._last:
                raise ValueError("timestamps must be non-decreasing")
            elapsed = now - self._last
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate_per_s)
        self._last = now

        if self._tokens >= cost:
            self._tokens -= cost
            return Decision(now, cost, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(now, cost, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter allowing ``limit`` units of cost per ``window_s``.

    The estimated usage at time ``t`` is
    ``previous_count * (1 - elapsed / window_s) + current_count`` where
    ``elapsed`` is the time since the current fixed window began.
    """

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        self._window_index: int | None = None
        self._previous = 0.0
        self._current = 0.0
        self._last: float | None = None

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        now = _timestamp(timestamp)
        cost = _positive("cost", cost)
        if cost > self.limit:
            raise ValueError("cost exceeds limit and can never be allowed")
        if self._last is not None and now < self._last:
            raise ValueError("timestamps must be non-decreasing")
        self._last = now
        self._advance(now)

        window_start = self._window_index * self.window_s
        elapsed = now - window_start
        estimate = self._previous * (1.0 - elapsed / self.window_s) + self._current
        if estimate + cost <= self.limit:
            self._current += cost
            return Decision(now, cost, True, 0.0, self.limit - estimate - cost)
        retry_after = self._retry_after(elapsed, cost)
        return Decision(now, cost, False, retry_after, max(0.0, self.limit - estimate))

    def _advance(self, now: float) -> None:
        index = math.floor(now / self.window_s)
        if self._window_index is None or index - self._window_index > 1:
            self._previous = 0.0
            self._current = 0.0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0.0
        self._window_index = index

    def _retry_after(self, elapsed: float, cost: float) -> float:
        budget = self.limit - self._current - cost
        if budget >= 0:
            # Allowed later in this window once the previous window's weight decays.
            needed = self.window_s * (1.0 - budget / self._previous)
            return max(0.0, needed - elapsed)
        # Must wait for the next window, where the current count becomes "previous".
        until_next = self.window_s - elapsed
        needed = self.window_s * (1.0 - (self.limit - cost) / self._current)
        return until_next + max(0.0, needed)


def simulate(limiter: Limiter, trace: Iterable[float | tuple[float, float]]) -> SimulationResult:
    """Replay ``trace`` against ``limiter`` and collect decisions and stats.

    Each trace entry is either a timestamp (cost ``1``) or a
    ``(timestamp, cost)`` pair.  Timestamps must be non-decreasing.
    """
    decisions: list[Decision] = []
    previous: float | None = None
    for entry in trace:
        if isinstance(entry, tuple):
            if len(entry) != 2:
                raise ValueError("trace entries must be timestamp or (timestamp, cost)")
            timestamp, cost = entry
        else:
            timestamp, cost = entry, 1.0
        now = _timestamp(timestamp)
        if previous is not None and now < previous:
            raise ValueError("trace timestamps must be non-decreasing")
        previous = now
        decisions.append(limiter.request(now, cost))

    total = len(decisions)
    allowed = sum(1 for decision in decisions if decision.allowed)
    denied = total - allowed
    return SimulationResult(
        decisions=tuple(decisions),
        total=total,
        allowed=allowed,
        denied=denied,
        rejection_rate=denied / total if total else 0.0,
        max_retry_after_s=max((decision.retry_after_s for decision in decisions), default=0.0),
    )
