"""Deterministic rate-limit simulators for API quotas.

Two classic limiters are provided, both driven purely by explicit float
timestamps (seconds) supplied by the caller, so simulations are reproducible
and never consult the wall clock:

* :class:`TokenBucket` refills ``rate_per_s`` tokens per second up to
  ``capacity`` and spends one token (or ``cost`` tokens) per request.
* :class:`SlidingWindowCounter` approximates a rolling window by weighting the
  previous fixed window's count by how much of it still overlaps the rolling
  window ending at the request time.

:func:`simulate` replays a trace of request timestamps through a limiter and
returns per-request decisions plus aggregate rejection statistics.

Invalid parameters and non-monotonic timestamps fail closed with
:class:`ValueError` before any limiter state is changed.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

# Tolerance for float comparisons so that retrying exactly at
# ``timestamp + retry_after_s`` is admitted despite rounding error.
_EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request."""

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions and aggregate rejection statistics for a trace."""

    decisions: tuple[Decision, ...]
    total_requests: int
    allowed: int
    rejected: int
    rejection_rate: float
    longest_rejection_streak: int


def _require_positive(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return number


def _require_timestamp(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("timestamp must be finite")
    return number


class _Limiter:
    """Shared timestamp bookkeeping for the concrete limiters."""

    def __init__(self) -> None:
        self._last_timestamp: float | None = None

    @property
    def last_timestamp(self) -> float | None:
        return self._last_timestamp

    def _check_request(self, timestamp: object, cost: object) -> tuple[float, float]:
        ts = _require_timestamp(timestamp)
        if self._last_timestamp is not None and ts < self._last_timestamp:
            raise ValueError("timestamps must be non-decreasing")
        amount = _require_positive("cost", cost)
        if amount > self._max_cost():
            raise ValueError("cost exceeds the limiter's capacity and could never be allowed")
        return ts, amount

    def _max_cost(self) -> float:
        raise NotImplementedError

    def allow(self, timestamp: float, cost: float = 1.0) -> Decision:
        raise NotImplementedError


class TokenBucket(_Limiter):
    """Token bucket holding at most ``capacity`` tokens, refilled continuously.

    The bucket starts full unless ``initial_tokens`` is given.
    """

    def __init__(
        self, rate_per_s: float, capacity: float, initial_tokens: float | None = None
    ) -> None:
        super().__init__()
        self.rate_per_s = _require_positive("rate_per_s", rate_per_s)
        self.capacity = _require_positive("capacity", capacity)
        if initial_tokens is None:
            tokens = self.capacity
        else:
            if isinstance(initial_tokens, bool) or not isinstance(initial_tokens, (int, float)):
                raise ValueError("initial_tokens must be a number")
            tokens = float(initial_tokens)
            if not math.isfinite(tokens) or not 0 <= tokens <= self.capacity:
                raise ValueError("initial_tokens must be between 0 and capacity")
        self._tokens = tokens

    def _max_cost(self) -> float:
        return self.capacity

    def allow(self, timestamp: float, cost: float = 1.0) -> Decision:
        ts, amount = self._check_request(timestamp, cost)
        tokens = self._tokens
        if self._last_timestamp is not None:
            elapsed = ts - self._last_timestamp
            tokens = min(self.capacity, tokens + elapsed * self.rate_per_s)
        self._last_timestamp = ts

        if tokens + _EPSILON >= amount:
            self._tokens = max(0.0, tokens - amount)
            return Decision(ts, True, 0.0, self._tokens)
        self._tokens = tokens
        retry_after = (amount - tokens) / self.rate_per_s
        return Decision(ts, False, retry_after, tokens)


class SlidingWindowCounter(_Limiter):
    """Sliding-window counter allowing about ``limit`` units per ``window_s``.

    Fixed windows are aligned to multiples of ``window_s``.  The estimated
    usage at time ``t`` is ``previous * (1 - elapsed / window_s) + current``
    where ``elapsed`` is the time since the current fixed window started.
    """

    def __init__(self, limit: float, window_s: float) -> None:
        super().__init__()
        self.limit = _require_positive("limit", limit)
        self.window_s = _require_positive("window_s", window_s)
        self._window_index: int | None = None
        self._current = 0.0
        self._previous = 0.0

    def _max_cost(self) -> float:
        return self.limit

    def _advance(self, ts: float) -> tuple[int, float, float]:
        index = math.floor(ts / self.window_s)
        if self._window_index is None or index > self._window_index + 1:
            return index, 0.0, 0.0
        if index == self._window_index + 1:
            return index, self._current, 0.0
        return index, self._previous, self._current

    def allow(self, timestamp: float, cost: float = 1.0) -> Decision:
        ts, amount = self._check_request(timestamp, cost)
        index, previous, current = self._advance(ts)
        elapsed = ts - index * self.window_s
        weight = max(0.0, 1.0 - elapsed / self.window_s)
        estimate = previous * weight + current

        self._last_timestamp = ts
        self._window_index = index
        self._previous = previous
        if estimate + amount <= self.limit + _EPSILON:
            self._current = current + amount
            remaining = max(0.0, self.limit - estimate - amount)
            return Decision(ts, True, 0.0, remaining)
        self._current = current
        retry_after = self._retry_after(elapsed, previous, current, amount)
        return Decision(ts, False, retry_after, max(0.0, self.limit - estimate))

    def _retry_after(self, elapsed: float, previous: float, current: float, amount: float) -> float:
        """Seconds until the weighted estimate leaves room for ``amount``."""
        headroom = self.limit - current - amount
        if headroom >= 0:
            # The previous window's contribution decays enough within this window.
            target_elapsed = self.window_s * (1.0 - headroom / previous)
            return max(0.0, target_elapsed - elapsed)
        # Wait for the next window, where ``current`` becomes the decaying count.
        next_headroom = self.limit - amount
        next_elapsed = 0.0
        if current > next_headroom:
            next_elapsed = self.window_s * (1.0 - next_headroom / current)
        return (self.window_s - elapsed) + next_elapsed


def simulate(limiter: TokenBucket | SlidingWindowCounter, trace: Iterable[float]) -> SimulationResult:
    """Replay request ``trace`` timestamps through ``limiter``, one unit each.

    The whole trace is validated before the limiter is touched, so an invalid
    trace raises :class:`ValueError` without partially mutating its state.
    """
    timestamps = [_require_timestamp(ts) for ts in trace]
    previous = limiter.last_timestamp
    for ts in timestamps:
        if previous is not None and ts < previous:
            raise ValueError("trace timestamps must be non-decreasing")
        previous = ts

    decisions: list[Decision] = []
    streak = longest = 0
    for ts in timestamps:
        decision = limiter.allow(ts)
        decisions.append(decision)
        streak = 0 if decision.allowed else streak + 1
        longest = max(longest, streak)

    total = len(decisions)
    allowed = sum(1 for decision in decisions if decision.allowed)
    rejected = total - allowed
    return SimulationResult(
        decisions=tuple(decisions),
        total_requests=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / total if total else 0.0,
        longest_rejection_streak=longest,
    )
