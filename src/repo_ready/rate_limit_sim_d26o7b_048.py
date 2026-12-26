"""Deterministic rate-limit simulators for API quota planning.

Two classic limiters are modelled:

* :class:`TokenBucket` holds up to ``capacity`` tokens and refills them
  continuously at ``refill_rate_per_s``.  A full bucket absorbs a burst of
  ``capacity`` requests at once.
* :class:`SlidingWindowCounter` approximates a sliding window by weighting the
  previous fixed window's count by how much of it still overlaps the sliding
  window, then adding the current window's count.  Windows are aligned to
  multiples of ``window_s``.

Both limiters are driven only by explicit float timestamps supplied by the
caller; nothing reads the wall clock, so a trace always yields the same
decisions.  Timestamps must be finite and non-decreasing.  Invalid parameters
and traces raise ``ValueError`` before any state is changed (fail-closed).

:func:`simulate` replays a trace of requests through a limiter and returns
per-request decisions together with aggregate rejection statistics.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

# Tolerance for float rounding, so a request retried exactly ``retry_after_s``
# later is not denied because refill arithmetic landed a hair short.
_EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``retry_after_s`` is ``0.0`` for allowed requests; for denied requests it
    is the shortest wait after which the same request would be allowed,
    assuming no other requests arrive meanwhile.  ``remaining`` is the quota
    left after the decision (tokens for a bucket, request budget for a window).
    """

    timestamp: float
    cost: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions and aggregate statistics for a replayed trace."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


class Limiter(Protocol):
    def request(self, timestamp: float, cost: float = 1.0) -> Decision: ...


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


def _check_cost(cost: float, limit: float) -> float:
    cost = _positive("cost", cost)
    if cost > limit:
        raise ValueError("cost exceeds limiter capacity and can never be allowed")
    return cost


class TokenBucket:
    """Token bucket that starts full unless ``initial_tokens`` is given.

    Refill is measured from the first request's timestamp onwards.
    """

    def __init__(
        self,
        capacity: float,
        refill_rate_per_s: float,
        initial_tokens: float | None = None,
    ) -> None:
        self.capacity = _positive("capacity", capacity)
        self.refill_rate_per_s = _positive("refill_rate_per_s", refill_rate_per_s)
        if initial_tokens is None:
            tokens = self.capacity
        else:
            if isinstance(initial_tokens, bool) or not isinstance(initial_tokens, (int, float)):
                raise ValueError("initial_tokens must be a number")
            if not 0 <= initial_tokens <= self.capacity:
                raise ValueError("initial_tokens must be between 0 and capacity")
            tokens = float(initial_tokens)
        self._tokens = tokens
        self._last: float | None = None

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        now = _timestamp(timestamp)
        cost = _check_cost(cost, self.capacity)
        if self._last is not None:
            if now < self._last:
                raise ValueError("timestamps must be non-decreasing")
            elapsed = now - self._last
            self._tokens = min(self.capacity, self._tokens + elapsed * self.refill_rate_per_s)
        self._last = now

        if self._tokens + _EPSILON >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(now, cost, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.refill_rate_per_s
        return Decision(now, cost, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter allowing about ``limit`` units per ``window_s``."""

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        self._window_index: int | None = None
        self._previous = 0.0
        self._current = 0.0
        self._last: float | None = None

    def _advance(self, now: float) -> None:
        index = math.floor(now / self.window_s)
        if self._window_index is not None and index != self._window_index:
            if index == self._window_index + 1:
                self._previous = self._current
            else:
                self._previous = 0.0
            self._current = 0.0
        self._window_index = index

    def _estimate(self, now: float) -> float:
        offset = now - self._window_index * self.window_s
        weight = max(0.0, 1.0 - offset / self.window_s)
        return self._previous * weight + self._current

    def _retry_after(self, now: float, cost: float) -> float:
        window_start = self._window_index * self.window_s
        headroom = self.limit - self._current - cost
        # Within the current window the estimate falls as the previous
        # window's weight decays linearly towards zero.
        if headroom >= 0 and self._previous > 0:
            offset = self.window_s * (1.0 - headroom / self._previous)
            if offset < self.window_s:
                return max(0.0, window_start + offset - now)
        # Otherwise wait into the next window, where the current count becomes
        # the decaying previous count.
        next_start = window_start + self.window_s
        offset = 0.0
        if self._current > 0:
            offset = max(0.0, self.window_s * (1.0 - (self.limit - cost) / self._current))
        return next_start + offset - now

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        now = _timestamp(timestamp)
        cost = _check_cost(cost, self.limit)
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


def _normalize_trace(
    trace: Iterable[float | tuple[float, float]],
) -> list[tuple[float, float]]:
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


def simulate(
    limiter: Limiter,
    trace: Iterable[float | tuple[float, float]],
) -> SimulationResult:
    """Replay ``trace`` through ``limiter`` and collect decisions and stats.

    Each trace entry is either a timestamp (cost ``1``) or a
    ``(timestamp, cost)`` pair.  Entry shapes, timestamps and ordering are
    validated before the limiter is touched, so a malformed or out-of-order
    trace raises ``ValueError`` without partially consuming quota.
    """
    requests = _normalize_trace(trace)
    decisions = tuple(limiter.request(timestamp, cost) for timestamp, cost in requests)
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
