"""Deterministic rate-limit simulators for API quotas.

Two classic limiters are modelled, both driven purely by explicit float
timestamps (seconds) supplied by the caller, so simulations are reproducible
and never consult the wall clock:

* :class:`TokenBucket` refills ``rate_per_s`` tokens per second up to
  ``capacity`` and admits a request when enough tokens are available.
* :class:`SlidingWindowCounter` approximates a sliding window by weighting the
  previous fixed window's count by how much of it still overlaps the sliding
  window, admitting a request while the weighted count stays within ``limit``.

:func:`simulate` replays a request trace through a limiter and returns the
per-request decisions together with aggregate rejection statistics.

Invalid parameters, non-finite or decreasing timestamps, and costs that could
never be admitted raise ``ValueError`` (fail closed) before any state changes.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

# Absorbs float rounding so e.g. 10 refills of 0.1 tokens count as 1 token.
_EPSILON = 1e-9

TraceEntry = float | tuple[float, float]


@dataclass(frozen=True)
class Decision:
    """Outcome of one request: admitted or not, and when to retry."""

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
    """Token bucket holding at most ``capacity`` tokens, refilled continuously."""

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
            if not 0 <= initial_tokens <= self.capacity:
                raise ValueError("initial_tokens must be between 0 and capacity")
            tokens = float(initial_tokens)
        self._tokens = tokens
        self._last: float | None = None

    @property
    def max_cost(self) -> float:
        return self.capacity

    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Try to take ``cost`` tokens at ``timestamp``."""
        now = _timestamp(timestamp)
        cost = _positive("cost", cost)
        if cost > self.capacity:
            raise ValueError("cost exceeds capacity and could never be admitted")
        if self._last is not None and now < self._last:
            raise ValueError("timestamps must be non-decreasing")

        if self._last is not None:
            elapsed = now - self._last
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate_per_s)
        self._last = now

        if self._tokens + _EPSILON >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(now, cost, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(now, cost, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter admitting at most ``limit`` cost per ``window_s``.

    Fixed windows are aligned to multiples of ``window_s``.  The estimated
    usage at time ``t`` is ``previous * (1 - fraction) + current`` where
    ``fraction`` is how far ``t`` lies into the current fixed window.
    """

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        self._window_start: float | None = None
        self._previous = 0.0
        self._current = 0.0
        self._last: float | None = None

    @property
    def max_cost(self) -> float:
        return self.limit

    def _advance(self, now: float) -> None:
        start = math.floor(now / self.window_s) * self.window_s
        if self._window_start is None:
            self._window_start = start
            return
        if start == self._window_start:
            return
        if math.isclose(start - self._window_start, self.window_s):
            self._previous = self._current
        else:
            self._previous = 0.0
        self._current = 0.0
        self._window_start = start

    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Try to record ``cost`` units of usage at ``timestamp``."""
        now = _timestamp(timestamp)
        cost = _positive("cost", cost)
        if cost > self.limit:
            raise ValueError("cost exceeds limit and could never be admitted")
        if self._last is not None and now < self._last:
            raise ValueError("timestamps must be non-decreasing")
        self._last = now
        self._advance(now)
        assert self._window_start is not None

        fraction = (now - self._window_start) / self.window_s
        estimate = self._previous * (1.0 - fraction) + self._current
        if estimate + cost <= self.limit + _EPSILON:
            self._current += cost
            remaining = max(0.0, self.limit - estimate - cost)
            return Decision(now, cost, True, 0.0, remaining)
        remaining = max(0.0, self.limit - estimate)
        return Decision(now, cost, False, self._retry_after(now, cost), remaining)

    def _retry_after(self, now: float, cost: float) -> float:
        assert self._window_start is not None
        headroom = self.limit - self._current - cost
        if headroom >= 0:
            # The previous window's weight decays enough within this window.
            fraction = 1.0 - headroom / self._previous
            ready_at = self._window_start + fraction * self.window_s
        else:
            # Wait for the next window, where the current count becomes the
            # decaying previous count.
            fraction = max(0.0, 1.0 - (self.limit - cost) / self._current)
            ready_at = self._window_start + (1.0 + fraction) * self.window_s
        return max(0.0, ready_at - now)


Limiter = TokenBucket | SlidingWindowCounter


def _normalize_trace(trace: Iterable[TraceEntry], max_cost: float) -> list[tuple[float, float]]:
    entries: list[tuple[float, float]] = []
    previous: float | None = None
    for entry in trace:
        if isinstance(entry, tuple):
            if len(entry) != 2:
                raise ValueError("trace entries must be timestamps or (timestamp, cost) pairs")
            timestamp, cost = _timestamp(entry[0]), _positive("cost", entry[1])
        else:
            timestamp, cost = _timestamp(entry), 1.0
        if cost > max_cost:
            raise ValueError("cost exceeds limiter capacity and could never be admitted")
        if previous is not None and timestamp < previous:
            raise ValueError("trace timestamps must be non-decreasing")
        previous = timestamp
        entries.append((timestamp, cost))
    return entries


def simulate(limiter: Limiter, trace: Iterable[TraceEntry]) -> SimulationResult:
    """Replay ``trace`` through ``limiter`` and summarize the decisions.

    Each trace entry is a timestamp (cost 1) or a ``(timestamp, cost)`` pair.
    The whole trace is validated before the limiter is touched, so an invalid
    trace raises ``ValueError`` without partially consuming quota.
    """
    entries = _normalize_trace(trace, limiter.max_cost)
    decisions = tuple(limiter.acquire(timestamp, cost) for timestamp, cost in entries)
    allowed = sum(1 for decision in decisions if decision.allowed)
    total = len(decisions)
    rejected = total - allowed
    return SimulationResult(
        decisions=decisions,
        total=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / total if total else 0.0,
        max_retry_after_s=max((decision.retry_after_s for decision in decisions), default=0.0),
    )
