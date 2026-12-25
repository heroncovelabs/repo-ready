"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven purely by explicit float timestamps in
seconds (no wall-clock reads), so a trace always produces the same decisions:

* :class:`TokenBucket` holds up to ``capacity`` tokens, refilled continuously
  at ``rate_per_s``.  The bucket starts full; each request costs one token.
* :class:`SlidingWindowCounter` approximates a sliding window by weighting the
  previous fixed window's count by how much of it still overlaps the sliding
  window: ``estimate = previous * (1 - elapsed / window_s) + current``.  A
  request is allowed while ``estimate + 1 <= limit``.

``simulate`` replays a non-decreasing trace of request timestamps (equal
timestamps model bursts) and returns per-request decisions with
``retry_after_s`` and remaining quota, plus aggregate rejection statistics.
Invalid parameters and non-monotonic traces fail closed with ``ValueError``
before any limiter state is changed.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

# Tolerance absorbing float rounding, so a request made exactly at
# ``timestamp + retry_after_s`` is allowed.
_EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``retry_after_s`` is ``0.0`` for allowed requests, otherwise the delay
    after which the same request would be allowed if no other traffic arrives.
    ``remaining`` is the quota left after the decision.
    """

    timestamp_s: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationReport:
    """Result of :func:`simulate`."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


class Limiter(Protocol):
    def check_timestamp(self, timestamp_s: float) -> None: ...

    def request(self, timestamp_s: float) -> Decision: ...


def _require_positive(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return float(value)


def _require_timestamp(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    if not math.isfinite(value):
        raise ValueError("timestamp must be finite")
    return float(value)


class _MonotonicClock:
    """Tracks the last timestamp seen and rejects time going backwards."""

    def __init__(self) -> None:
        self._last_s: float | None = None

    def check_timestamp(self, timestamp_s: float) -> None:
        timestamp_s = _require_timestamp(timestamp_s)
        if self._last_s is not None and timestamp_s < self._last_s:
            raise ValueError("timestamps must be non-decreasing")

    def _advance_clock(self, timestamp_s: float) -> float:
        self.check_timestamp(timestamp_s)
        self._last_s = float(timestamp_s)
        return self._last_s


class TokenBucket(_MonotonicClock):
    """Token bucket refilled continuously at ``rate_per_s`` up to ``capacity``."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        super().__init__()
        self.rate_per_s = _require_positive("rate_per_s", rate_per_s)
        self.capacity = _require_positive("capacity", capacity)
        if self.capacity < 1:
            raise ValueError("capacity must be at least 1")
        self.tokens = self.capacity

    def request(self, timestamp_s: float) -> Decision:
        previous_s = self._last_s
        now_s = self._advance_clock(timestamp_s)
        if previous_s is not None:
            refill = (now_s - previous_s) * self.rate_per_s
            self.tokens = min(self.capacity, self.tokens + refill)
        if self.tokens + _EPSILON >= 1:
            self.tokens = max(0.0, self.tokens - 1)
            return Decision(now_s, True, 0.0, self.tokens)
        retry_after_s = (1 - self.tokens) / self.rate_per_s
        return Decision(now_s, False, retry_after_s, self.tokens)


class SlidingWindowCounter(_MonotonicClock):
    """Sliding-window counter allowing ``limit`` requests per ``window_s``.

    Fixed windows are aligned to multiples of ``window_s``.
    """

    def __init__(self, limit: float, window_s: float) -> None:
        super().__init__()
        self.limit = _require_positive("limit", limit)
        if self.limit < 1:
            raise ValueError("limit must be at least 1")
        self.window_s = _require_positive("window_s", window_s)
        self._window_index: int | None = None
        self.current_count = 0
        self.previous_count = 0

    def _roll_window(self, now_s: float) -> None:
        index = math.floor(now_s / self.window_s)
        if self._window_index is None or index > self._window_index + 1:
            self.previous_count = 0
            self.current_count = 0
        elif index == self._window_index + 1:
            self.previous_count = self.current_count
            self.current_count = 0
        self._window_index = index

    def _estimate(self, now_s: float) -> float:
        start_s = self._window_start_s()
        overlap = 1 - (now_s - start_s) / self.window_s
        return self.previous_count * overlap + self.current_count

    def _window_start_s(self) -> float:
        assert self._window_index is not None
        return self._window_index * self.window_s

    def _retry_after_s(self, now_s: float) -> float:
        start_s = self._window_start_s()
        headroom = self.limit - self.current_count - 1
        if headroom >= 0:
            # Wait until the previous window's weight decays enough.
            fraction = 1 - headroom / self.previous_count
            return start_s + fraction * self.window_s - now_s
        # Current window is full: wait for the next window, where the current
        # count becomes the decaying previous count.
        fraction = max(0.0, 1 - (self.limit - 1) / self.current_count)
        return start_s + (1 + fraction) * self.window_s - now_s

    def request(self, timestamp_s: float) -> Decision:
        now_s = self._advance_clock(timestamp_s)
        self._roll_window(now_s)
        estimate = self._estimate(now_s)
        if estimate + 1 <= self.limit + _EPSILON:
            self.current_count += 1
            remaining = max(0.0, self.limit - estimate - 1)
            return Decision(now_s, True, 0.0, remaining)
        remaining = max(0.0, self.limit - estimate)
        return Decision(now_s, False, self._retry_after_s(now_s), remaining)


def simulate(limiter: Limiter, timestamps: Sequence[float]) -> SimulationReport:
    """Replay ``timestamps`` through ``limiter`` and summarise the decisions.

    The whole trace is validated before the limiter is touched, so an invalid
    trace raises ``ValueError`` without consuming any quota.
    """
    if isinstance(timestamps, (str, bytes)) or not isinstance(timestamps, Sequence):
        raise ValueError("timestamps must be a sequence of numbers")
    trace = [_require_timestamp(value) for value in timestamps]
    if trace:
        limiter.check_timestamp(trace[0])
    if any(later < earlier for earlier, later in zip(trace, trace[1:])):
        raise ValueError("timestamps must be non-decreasing")

    decisions = tuple(limiter.request(timestamp_s) for timestamp_s in trace)
    allowed = sum(1 for decision in decisions if decision.allowed)
    rejected = len(decisions) - allowed
    return SimulationReport(
        decisions=decisions,
        total=len(decisions),
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / len(decisions) if decisions else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
