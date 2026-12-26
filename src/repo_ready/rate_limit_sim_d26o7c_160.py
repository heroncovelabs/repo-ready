"""Deterministic token-bucket and sliding-window-counter rate-limit simulators.

Both limiters are driven entirely by explicit float timestamps (seconds) passed
by the caller; nothing here reads the wall clock, so replaying the same trace
always yields the same decisions.

* :class:`TokenBucket` starts full, refills continuously at ``refill_rate``
  tokens per second up to ``capacity``, and lets a request through when enough
  tokens are available.
* :class:`SlidingWindowCounter` keeps counts for the current and previous
  fixed windows (aligned to multiples of ``window_s`` from ``t = 0``) and
  estimates the sliding count as ``previous * (1 - elapsed / window_s) +
  current``.

Denied requests consume nothing.  Every decision reports ``retry_after_s``:
the shortest wait after which the same request would be allowed, assuming no
other requests arrive in between (``0.0`` when allowed).

Invalid parameters, non-finite or decreasing timestamps, and request costs
that could never be satisfied raise ``ValueError`` (fail closed).
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol, Union

# Tolerance absorbing float rounding so that e.g. ten refills of 0.1 tokens
# allow a 1-token request, and waiting exactly ``retry_after_s`` succeeds.
_EPSILON = 1e-9

TraceEntry = Union[float, tuple[float, float]]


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
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return float(value)


def _timestamp(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    if not math.isfinite(value):
        raise ValueError("timestamp must be finite")
    return float(value)


class _MonotonicClock:
    """Tracks the last seen timestamp and rejects time going backwards."""

    def __init__(self) -> None:
        self._last: float | None = None

    def advance(self, timestamp: float) -> float:
        now = _timestamp(timestamp)
        if self._last is not None and now < self._last:
            raise ValueError("timestamps must be non-decreasing")
        self._last = now
        return now


class TokenBucket:
    """Token bucket holding up to ``capacity`` tokens, refilled continuously."""

    def __init__(self, capacity: float, refill_rate: float) -> None:
        self.capacity = _positive("capacity", capacity)
        self.refill_rate = _positive("refill_rate", refill_rate)
        self._tokens = self.capacity
        self._clock = _MonotonicClock()
        self._last_refill: float | None = None

    @property
    def tokens(self) -> float:
        """Tokens available as of the last processed request."""
        return self._tokens

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        now = self._clock.advance(timestamp)
        cost = _positive("cost", cost)
        if cost > self.capacity:
            raise ValueError("cost exceeds capacity and can never be allowed")
        if self._last_refill is not None:
            elapsed = now - self._last_refill
            self._tokens = min(self.capacity, self._tokens + elapsed * self.refill_rate)
        self._last_refill = now

        if self._tokens + _EPSILON >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(now, cost, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.refill_rate
        return Decision(now, cost, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter allowing ``limit`` units per ``window_s`` seconds."""

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        self._clock = _MonotonicClock()
        self._window_index: int | None = None
        self._current = 0.0
        self._previous = 0.0

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        now = self._clock.advance(timestamp)
        cost = _positive("cost", cost)
        if cost > self.limit:
            raise ValueError("cost exceeds limit and can never be allowed")
        self._roll(math.floor(now / self.window_s))
        elapsed = now - self._window_index * self.window_s
        estimate = self._estimate(elapsed)

        if estimate + cost <= self.limit + _EPSILON:
            self._current += cost
            remaining = max(0.0, self.limit - (estimate + cost))
            return Decision(now, cost, True, 0.0, remaining)
        remaining = max(0.0, self.limit - estimate)
        return Decision(now, cost, False, self._retry_after(elapsed, cost), remaining)

    def _roll(self, index: int) -> None:
        if self._window_index is None or index - self._window_index > 1:
            self._previous = 0.0
            self._current = 0.0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0.0
        self._window_index = index

    def _estimate(self, elapsed: float) -> float:
        weight = 1.0 - elapsed / self.window_s
        return self._previous * weight + self._current

    def _retry_after(self, elapsed: float, cost: float) -> float:
        # Still inside the current window: wait for the previous window's
        # weighted contribution to decay enough.
        headroom = self.limit - self._current - cost
        if headroom > 0 and self._previous > 0:
            target = self.window_s * (1.0 - headroom / self._previous)
            return max(0.0, target - elapsed)
        # Otherwise wait for the next window, where the current count becomes
        # the decaying previous count.
        until_next = self.window_s - elapsed
        if self._current == 0:
            return until_next
        target = self.window_s * (1.0 - (self.limit - cost) / self._current)
        return until_next + max(0.0, target)


def simulate(limiter: Limiter, trace: Iterable[TraceEntry]) -> SimulationResult:
    """Feed ``trace`` through ``limiter`` and collect decisions and stats.

    Each trace entry is either a timestamp (cost ``1.0``) or a
    ``(timestamp, cost)`` pair.  Timestamps must be non-decreasing.
    """
    decisions: list[Decision] = []
    for entry in trace:
        if isinstance(entry, tuple):
            if len(entry) != 2:
                raise ValueError("trace entries must be timestamp or (timestamp, cost)")
            timestamp, cost = entry
        else:
            timestamp, cost = entry, 1.0
        decisions.append(limiter.request(timestamp, cost))

    total = len(decisions)
    allowed = sum(1 for d in decisions if d.allowed)
    denied = total - allowed
    return SimulationResult(
        decisions=tuple(decisions),
        total=total,
        allowed=allowed,
        denied=denied,
        rejection_rate=denied / total if total else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
