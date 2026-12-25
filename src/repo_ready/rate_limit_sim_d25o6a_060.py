"""Deterministic rate-limit simulators for API quota planning.

Two limiters are provided, both driven purely by caller-supplied float
timestamps (seconds) so simulations are reproducible and never consult the
wall clock:

* :class:`TokenBucket` refills ``rate_per_s`` tokens per second up to
  ``capacity`` and admits a request when enough tokens are available.  It
  absorbs bursts up to ``capacity`` and then throttles to the refill rate.
* :class:`SlidingWindowCounter` approximates a sliding window by weighting the
  previous fixed window's count by how much of it still overlaps the sliding
  window, admitting at most ``limit`` requests per ``window_s`` seconds.

:func:`simulate` replays a request trace through a limiter and returns
per-request decisions together with aggregate rejection statistics.

Invalid parameters and non-monotonic timestamps fail closed with
``ValueError`` rather than being silently clamped.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

# Absorbs float rounding so a request retried exactly ``retry_after_s`` later
# is admitted (for example 0.1 tokens/s refilled over 10 s).
_EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request.

    ``remaining`` is the quota left after the decision (tokens for a bucket,
    request slots for a sliding window).  ``retry_after_s`` is ``0.0`` for
    allowed requests and otherwise the minimum wait until the same request
    would be admitted, assuming no other traffic.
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
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


class Limiter(Protocol):
    def request(self, now: float, cost: float = 1.0) -> Decision: ...


def _require_positive(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return float(value)


def _require_timestamp(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    if not math.isfinite(value):
        raise ValueError("timestamp must be finite")
    return float(value)


class _MonotonicClock:
    """Tracks the last seen timestamp and rejects time going backwards."""

    def __init__(self) -> None:
        self._last: float | None = None

    def advance(self, now: float) -> float:
        now = _require_timestamp(now)
        if self._last is not None and now < self._last:
            raise ValueError("timestamps must be non-decreasing")
        self._last = now
        return now


class TokenBucket:
    """Token bucket holding up to ``capacity`` tokens refilled at ``rate_per_s``.

    The bucket starts full unless ``initial_tokens`` is given.  The first
    request establishes the reference time for refills.
    """

    def __init__(
        self, rate_per_s: float, capacity: float, initial_tokens: float | None = None
    ) -> None:
        self.rate_per_s = _require_positive("rate_per_s", rate_per_s)
        self.capacity = _require_positive("capacity", capacity)
        if initial_tokens is None:
            tokens = self.capacity
        else:
            if isinstance(initial_tokens, bool) or not isinstance(initial_tokens, (int, float)):
                raise ValueError("initial_tokens must be a number")
            if not math.isfinite(initial_tokens) or not 0 <= initial_tokens <= self.capacity:
                raise ValueError("initial_tokens must be between 0 and capacity")
            tokens = float(initial_tokens)
        self._tokens = tokens
        self._clock = _MonotonicClock()
        self._last_refill: float | None = None

    def request(self, now: float, cost: float = 1.0) -> Decision:
        now = self._clock.advance(now)
        cost = _require_positive("cost", cost)
        if cost > self.capacity:
            raise ValueError("cost must not exceed capacity")
        self._refill(now)
        if self._tokens + _EPSILON >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(now, cost, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(now, cost, False, retry_after, self._tokens)

    def _refill(self, now: float) -> None:
        if self._last_refill is not None:
            elapsed = now - self._last_refill
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate_per_s)
        self._last_refill = now


class SlidingWindowCounter:
    """Sliding-window counter admitting about ``limit`` units per ``window_s``.

    Time is divided into fixed windows aligned to multiples of ``window_s``.
    The estimated usage at ``now`` is the current window's count plus the
    previous window's count scaled by the fraction of it still inside the
    sliding window ending at ``now``.
    """

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _require_positive("limit", limit)
        self.window_s = _require_positive("window_s", window_s)
        self._clock = _MonotonicClock()
        self._window_index: int | None = None
        self._current = 0.0
        self._previous = 0.0

    def request(self, now: float, cost: float = 1.0) -> Decision:
        now = self._clock.advance(now)
        cost = _require_positive("cost", cost)
        if cost > self.limit:
            raise ValueError("cost must not exceed limit")
        self._roll(now)
        window_start = self._window_index * self.window_s
        fraction = (now - window_start) / self.window_s
        estimate = self._current + self._previous * (1.0 - fraction)
        if estimate + cost <= self.limit + _EPSILON:
            self._current += cost
            remaining = max(0.0, self.limit - estimate - cost)
            return Decision(now, cost, True, 0.0, remaining)
        retry_after = self._retry_after(now, window_start, cost)
        return Decision(now, cost, False, retry_after, max(0.0, self.limit - estimate))

    def _roll(self, now: float) -> None:
        index = math.floor(now / self.window_s)
        if self._window_index is None:
            self._window_index = index
        elif index > self._window_index:
            self._previous = self._current if index == self._window_index + 1 else 0.0
            self._current = 0.0
            self._window_index = index

    def _retry_after(self, now: float, window_start: float, cost: float) -> float:
        headroom = self.limit - self._current - cost
        if headroom >= 0:
            # The previous window's weight decays linearly within this window.
            fraction = 1.0 - headroom / self._previous
            return max(0.0, window_start + fraction * self.window_s - now)
        # Wait for the next window, where the current count becomes "previous".
        next_start = window_start + self.window_s
        fraction = max(0.0, 1.0 - (self.limit - cost) / self._current)
        return next_start + fraction * self.window_s - now


def simulate(
    limiter: Limiter, trace: Iterable[float | tuple[float, float]]
) -> SimulationResult:
    """Replay ``trace`` through ``limiter`` and summarize the outcome.

    Each trace entry is a timestamp (cost 1) or a ``(timestamp, cost)`` pair.
    The whole trace is validated first, so a non-monotonic or malformed trace
    raises ``ValueError`` before any request reaches the limiter.
    """
    requests: list[tuple[float, float]] = []
    previous: float | None = None
    for entry in trace:
        if isinstance(entry, tuple):
            if len(entry) != 2:
                raise ValueError("trace entries must be timestamps or (timestamp, cost) pairs")
            timestamp, cost = _require_timestamp(entry[0]), _require_positive("cost", entry[1])
        else:
            timestamp, cost = _require_timestamp(entry), 1.0
        if previous is not None and timestamp < previous:
            raise ValueError("trace timestamps must be non-decreasing")
        previous = timestamp
        requests.append((timestamp, cost))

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
