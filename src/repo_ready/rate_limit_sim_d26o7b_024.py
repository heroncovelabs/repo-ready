"""Deterministic rate-limit simulators for API quotas.

Two classic limiters are modelled, both driven purely by explicit float
timestamps (seconds) supplied by the caller, so simulations never consult the
wall clock and always replay identically:

* :class:`TokenBucket` refills ``rate_per_s`` tokens per second up to
  ``capacity``; a request is allowed when enough tokens are available.
* :class:`SlidingWindowCounter` approximates a sliding window by weighting the
  previous fixed window's count by its remaining overlap with the sliding
  window and adding the current window's count.

Each call to ``acquire`` returns a :class:`Decision` with the allow/deny
verdict, the seconds to wait before an identical request would succeed
(``retry_after_s``) and the remaining quota.  :func:`simulate` replays a whole
request trace and aggregates rejection statistics.

All invalid inputs (non-positive rates or capacities, non-finite numbers,
timestamps that go backwards) fail closed with ``ValueError``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

# Tolerance absorbing float rounding so that waiting exactly ``retry_after_s``
# is always enough for the retried request to be admitted.
_EPS = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request against a limiter."""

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


class Limiter(Protocol):
    def acquire(self, now: float, cost: float = 1.0) -> Decision: ...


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
    """Token bucket refilling continuously at ``rate_per_s`` up to ``capacity``.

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
            if not math.isfinite(initial_tokens) or not 0 <= initial_tokens <= self.capacity:
                raise ValueError("initial_tokens must be between 0 and capacity")
            tokens = float(initial_tokens)
        self._tokens = tokens
        self._last: float | None = None

    def acquire(self, now: float, cost: float = 1.0) -> Decision:
        now = _timestamp(now)
        cost = _positive("cost", cost)
        if cost > self.capacity:
            raise ValueError("cost exceeds capacity and could never be allowed")
        if self._last is not None:
            if now < self._last:
                raise ValueError("timestamps must be non-decreasing")
            elapsed = now - self._last
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate_per_s)
        self._last = now

        if self._tokens + _EPS >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window-counter limiter allowing ``limit`` units per ``window_s``.

    Fixed windows are aligned to multiples of ``window_s`` from timestamp 0.
    The estimated usage at time ``t`` is
    ``previous_count * (1 - elapsed / window_s) + current_count``.
    """

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        self._window_start: float | None = None
        self._current = 0.0
        self._previous = 0.0
        self._last: float | None = None

    def _roll(self, now: float) -> None:
        start = math.floor(now / self.window_s) * self.window_s
        if self._window_start is None:
            self._window_start = start
        elif start > self._window_start:
            if start - self._window_start == self.window_s:
                self._previous = self._current
            else:
                self._previous = 0.0
            self._current = 0.0
            self._window_start = start

    def _estimate(self, now: float) -> float:
        assert self._window_start is not None
        weight = 1.0 - (now - self._window_start) / self.window_s
        return self._previous * weight + self._current

    def _retry_after(self, now: float, cost: float) -> float:
        assert self._window_start is not None
        if self._current + cost <= self.limit + _EPS:
            # Admissible later in this window once the previous window's
            # weight has decayed enough.
            start, previous, current = self._window_start, self._previous, self._current
        else:
            # Must wait for the next window, where this window becomes previous.
            start, previous, current = self._window_start + self.window_s, self._current, 0.0
        if previous <= 0:
            return max(0.0, start - now)
        offset = self.window_s * (1.0 - (self.limit - cost - current) / previous)
        return max(0.0, start + max(0.0, offset) - now)

    def acquire(self, now: float, cost: float = 1.0) -> Decision:
        now = _timestamp(now)
        cost = _positive("cost", cost)
        if cost > self.limit:
            raise ValueError("cost exceeds limit and could never be allowed")
        if self._last is not None and now < self._last:
            raise ValueError("timestamps must be non-decreasing")
        self._last = now
        self._roll(now)

        estimate = self._estimate(now)
        if estimate + cost <= self.limit + _EPS:
            self._current += cost
            return Decision(now, True, 0.0, max(0.0, self.limit - estimate - cost))
        return Decision(now, False, self._retry_after(now, cost), max(0.0, self.limit - estimate))


def simulate(limiter: Limiter, trace: Iterable[float], cost: float = 1.0) -> SimulationResult:
    """Replay request timestamps ``trace`` against ``limiter``.

    The whole trace is validated before any request is applied, so an invalid
    trace raises ``ValueError`` without mutating the limiter.
    """
    timestamps = [_timestamp(value) for value in trace]
    for earlier, later in zip(timestamps, timestamps[1:]):
        if later < earlier:
            raise ValueError("trace timestamps must be non-decreasing")
    _positive("cost", cost)

    decisions = tuple(limiter.acquire(now, cost) for now in timestamps)
    allowed = sum(1 for decision in decisions if decision.allowed)
    total = len(decisions)
    rejected = total - allowed
    return SimulationResult(
        decisions=decisions,
        total=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / total if total else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
