"""Deterministic rate-limit simulators for API quotas.

Two classic limiters are provided, both driven by explicit float timestamps
(seconds) instead of the wall clock, so a request trace always produces the
same decisions:

* :class:`TokenBucket` refills ``rate_per_s`` tokens per second up to
  ``capacity``; a request is allowed when enough tokens are available.
* :class:`SlidingWindowCounter` approximates a sliding window of length
  ``window_s`` by weighting the previous fixed window's count by how much of
  it still overlaps the sliding window, and allows at most ``limit`` requests.

Each request yields a :class:`Decision` with the allow/deny outcome, how long
to wait before the same request would be allowed (``retry_after_s``), and the
remaining quota.  :func:`simulate` runs a whole trace and aggregates rejection
statistics.  Invalid parameters and non-monotonic or non-finite timestamps
fail closed with ``ValueError`` before any limiter state is changed.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

# Tolerance for float accumulation error, e.g. ``(0.3 - 0.2) * 10`` tokens
# landing just below 1.0 when exactly one token should have been refilled.
_EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of one request."""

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
    def check_timestamp(self, timestamp: float) -> None: ...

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

    def check_timestamp(self, timestamp: float) -> None:
        """Raise ``ValueError`` unless ``timestamp`` is finite and not in the past."""
        timestamp = _timestamp(timestamp)
        if self._last is not None and timestamp < self._last:
            raise ValueError("timestamps must be non-decreasing")

    def _advance(self, timestamp: float) -> float:
        self.check_timestamp(timestamp)
        self._last = float(timestamp)
        return self._last


class TokenBucket(_MonotonicClock):
    """Token bucket that starts full unless ``initial_tokens`` is given."""

    def __init__(
        self, rate_per_s: float, capacity: float, initial_tokens: float | None = None
    ) -> None:
        super().__init__()
        self.rate_per_s = _positive("rate_per_s", rate_per_s)
        self.capacity = _positive("capacity", capacity)
        if initial_tokens is None:
            self.tokens = self.capacity
        else:
            if isinstance(initial_tokens, bool) or not isinstance(initial_tokens, (int, float)):
                raise ValueError("initial_tokens must be a number")
            if not 0 <= initial_tokens <= self.capacity:
                raise ValueError("initial_tokens must be between 0 and capacity")
            self.tokens = float(initial_tokens)

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Try to take ``cost`` tokens at ``timestamp``."""
        cost = _positive("cost", cost)
        if cost > self.capacity:
            raise ValueError("cost must not exceed capacity")
        previous = self._last
        now = self._advance(timestamp)
        if previous is not None:
            refill = (now - previous) * self.rate_per_s
            self.tokens = min(self.capacity, self.tokens + refill)

        if self.tokens + _EPSILON >= cost:
            self.tokens = max(0.0, self.tokens - cost)
            return Decision(now, True, 0.0, self.tokens)
        retry_after = (cost - self.tokens) / self.rate_per_s
        return Decision(now, False, retry_after, self.tokens)


class SlidingWindowCounter(_MonotonicClock):
    """Sliding-window counter over fixed windows aligned to multiples of ``window_s``."""

    def __init__(self, limit: float, window_s: float) -> None:
        super().__init__()
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        self._window_index: int | None = None
        self._current = 0.0
        self._previous = 0.0

    def _roll(self, now: float) -> int:
        index = math.floor(now / self.window_s)
        if self._window_index is not None:
            if index == self._window_index + 1:
                self._previous = self._current
                self._current = 0.0
            elif index > self._window_index + 1:
                self._previous = 0.0
                self._current = 0.0
        self._window_index = index
        return index

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Try to count ``cost`` requests at ``timestamp``."""
        cost = _positive("cost", cost)
        if cost > self.limit:
            raise ValueError("cost must not exceed limit")
        now = self._advance(timestamp)
        index = self._roll(now)
        window_start = index * self.window_s
        overlap = 1.0 - (now - window_start) / self.window_s
        estimate = self._previous * overlap + self._current

        if estimate + cost <= self.limit + _EPSILON:
            self._current += cost
            remaining = max(0.0, self.limit - estimate - cost)
            return Decision(now, True, 0.0, remaining)
        retry_after = self._retry_after(now, window_start, cost)
        return Decision(now, False, retry_after, max(0.0, self.limit - estimate))

    def _retry_after(self, now: float, window_start: float, cost: float) -> float:
        """Return seconds until ``previous * overlap + current + cost <= limit``."""
        headroom = self.limit - self._current - cost
        if headroom >= 0:
            # The previous window's weight must decay within the current window.
            fraction = 1.0 - headroom / self._previous
            return max(0.0, window_start + fraction * self.window_s - now)
        # Only after rolling over does the current count become the decaying one.
        fraction = max(0.0, 1.0 - (self.limit - cost) / self._current)
        return window_start + (1.0 + fraction) * self.window_s - now


def simulate(limiter: Limiter, trace: Iterable[float], cost: float = 1.0) -> SimulationResult:
    """Run every timestamp in ``trace`` through ``limiter``.

    The whole trace is validated first, so a non-monotonic or non-finite
    timestamp raises ``ValueError`` without changing the limiter's state.
    """
    timestamps = [_timestamp(value) for value in trace]
    if timestamps:
        limiter.check_timestamp(timestamps[0])
    for earlier, later in zip(timestamps, timestamps[1:]):
        if later < earlier:
            raise ValueError("trace timestamps must be non-decreasing")

    decisions = tuple(limiter.request(t, cost) for t in timestamps)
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
