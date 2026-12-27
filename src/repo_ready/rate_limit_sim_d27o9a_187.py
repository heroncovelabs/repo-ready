"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven purely by caller-supplied float
timestamps (seconds) so simulations are reproducible and never consult the
wall clock:

* :class:`TokenBucket` refills ``rate_per_s`` tokens per second up to
  ``capacity`` and admits a request when enough tokens are available, which
  lets it absorb bursts of up to ``capacity`` requests.
* :class:`SlidingWindowCounter` approximates a sliding window by weighting the
  previous fixed window's count by how much of it still overlaps the sliding
  window, admitting a request while the estimate stays within ``limit``.

:func:`simulate` replays a request trace through a limiter and returns the
per-request decisions together with aggregate rejection statistics.

Invalid parameters and non-monotonic timestamps fail closed with
``ValueError`` before any limiter state is modified.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

# Tolerance for float comparisons so that retrying exactly after
# ``retry_after_s`` is admitted despite rounding error.
_EPS = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request presented to a limiter."""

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
    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision: ...


def _require_positive(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return float(value)


def _require_timestamp(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    if not math.isfinite(value) or value < 0:
        raise ValueError("timestamp must be a non-negative finite number")
    return float(value)


class _MonotonicClock:
    """Tracks the last seen timestamp and rejects time travel."""

    def __init__(self) -> None:
        self._last: float | None = None

    def check(self, timestamp: float) -> float:
        t = _require_timestamp(timestamp)
        if self._last is not None and t < self._last:
            raise ValueError("timestamps must be non-decreasing")
        return t

    def commit(self, timestamp: float) -> None:
        self._last = timestamp


class TokenBucket:
    """Token-bucket limiter starting full unless ``initial_tokens`` is given."""

    def __init__(
        self,
        rate_per_s: float,
        capacity: float,
        initial_tokens: float | None = None,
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
        self._updated_at: float | None = None
        self._clock = _MonotonicClock()

    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        t = self._clock.check(timestamp)
        cost = _require_positive("cost", cost)
        if cost > self.capacity:
            raise ValueError("cost must not exceed capacity")
        self._clock.commit(t)

        if self._updated_at is not None:
            elapsed = t - self._updated_at
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate_per_s)
        self._updated_at = t

        if self._tokens + _EPS >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(t, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(t, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window-counter limiter with windows aligned to multiples of ``window_s``."""

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _require_positive("limit", limit)
        self.window_s = _require_positive("window_s", window_s)
        self._window_index: int | None = None
        self._current = 0.0
        self._previous = 0.0
        self._clock = _MonotonicClock()

    def _advance(self, t: float) -> int:
        index = math.floor(t / self.window_s)
        if self._window_index is None or index > self._window_index + 1:
            self._previous = 0.0
            self._current = 0.0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0.0
        self._window_index = index
        return index

    def _estimate(self, t: float, index: int) -> float:
        elapsed_fraction = (t - index * self.window_s) / self.window_s
        return self._previous * (1.0 - elapsed_fraction) + self._current

    def _retry_after(self, t: float, index: int, cost: float) -> float:
        if self._current + cost <= self.limit + _EPS:
            # Waiting within this window lets the previous window's weight decay.
            fraction = 1.0 - (self.limit - self._current - cost) / self._previous
            target = (index + fraction) * self.window_s
        else:
            # The current window is exhausted; wait until its weight decays
            # enough in the next window.
            fraction = max(0.0, 1.0 - (self.limit - cost) / self._current)
            target = (index + 1 + fraction) * self.window_s
        return max(0.0, target - t)

    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        t = self._clock.check(timestamp)
        cost = _require_positive("cost", cost)
        if cost > self.limit:
            raise ValueError("cost must not exceed limit")
        self._clock.commit(t)

        index = self._advance(t)
        estimate = self._estimate(t, index)
        if estimate + cost <= self.limit + _EPS:
            self._current += cost
            return Decision(t, True, 0.0, max(0.0, self.limit - estimate - cost))
        retry_after = self._retry_after(t, index, cost)
        return Decision(t, False, retry_after, max(0.0, self.limit - estimate))


def simulate(limiter: Limiter, timestamps: Iterable[float], cost: float = 1.0) -> SimulationResult:
    """Replay ``timestamps`` through ``limiter``, each request costing ``cost``.

    The whole trace is validated as finite, non-negative and non-decreasing
    before any request reaches the limiter.
    """
    trace = [_require_timestamp(t) for t in timestamps]
    if any(later < earlier for earlier, later in zip(trace, trace[1:])):
        raise ValueError("trace timestamps must be non-decreasing")
    _require_positive("cost", cost)

    decisions = tuple(limiter.acquire(t, cost) for t in trace)
    allowed = sum(1 for d in decisions if d.allowed)
    rejected = len(decisions) - allowed
    return SimulationResult(
        decisions=decisions,
        total=len(decisions),
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / len(decisions) if decisions else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
