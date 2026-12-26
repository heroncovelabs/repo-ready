"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven purely by caller-supplied float
timestamps (seconds) so simulations are reproducible and never consult the
wall clock:

* :class:`TokenBucket` refills continuously at ``rate_per_s`` up to
  ``capacity`` tokens; each request spends ``cost`` tokens.
* :class:`SlidingWindowCounter` approximates a rolling window by weighting the
  previous fixed window's count by how much of it still overlaps the rolling
  window, plus the current window's count.  Windows are aligned to multiples of
  ``window_s``.

:func:`simulate` replays a trace of timestamps through a limiter and returns
per-request decisions together with aggregate rejection statistics.

All parameters are validated fail-closed: non-positive rates, capacities or
windows, non-finite numbers and timestamps that move backwards raise
``ValueError``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

# Absolute slack for float comparisons, so that retrying exactly after
# ``retry_after_s`` is allowed despite rounding in the refill arithmetic.
_EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request.

    ``remaining`` is the quota left after the decision (tokens for a bucket,
    weighted request slots for a sliding window).  ``retry_after_s`` is ``0.0``
    for allowed requests, otherwise the delay until the same request would be
    allowed if no other requests arrive.
    """

    timestamp: float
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


def _positive(name: str, value: float) -> float:
    number = _finite(name, value)
    if number <= 0:
        raise ValueError(f"{name} must be positive")
    return number


def _finite(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


class _Limiter:
    """Shared timestamp bookkeeping for the limiters."""

    def __init__(self, max_cost: float) -> None:
        self._max_cost = max_cost
        self._last: float | None = None

    @property
    def last_timestamp(self) -> float | None:
        return self._last

    def _advance(self, timestamp: float, cost: float) -> tuple[float, float]:
        now = _finite("timestamp", timestamp)
        if self._last is not None and now < self._last:
            raise ValueError("timestamps must be non-decreasing")
        amount = _positive("cost", cost)
        if amount > self._max_cost:
            raise ValueError("cost exceeds limiter capacity and can never be allowed")
        self._last = now
        return now, amount

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        raise NotImplementedError


class TokenBucket(_Limiter):
    """Token bucket refilling at ``rate_per_s`` up to ``capacity`` tokens.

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
            tokens = _finite("initial_tokens", initial_tokens)
            if not 0 <= tokens <= self.capacity:
                raise ValueError("initial_tokens must be between 0 and capacity")
        super().__init__(max_cost=self.capacity)
        self._tokens = tokens

    @property
    def tokens(self) -> float:
        return self._tokens

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        previous = self._last
        now, amount = self._advance(timestamp, cost)
        if previous is not None:
            refill = (now - previous) * self.rate_per_s
            self._tokens = min(self.capacity, self._tokens + refill)

        if self._tokens + _EPSILON >= amount:
            self._tokens = max(0.0, self._tokens - amount)
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (amount - self._tokens) / self.rate_per_s
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter(_Limiter):
    """Sliding-window counter allowing ``limit`` requests per ``window_s``."""

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        super().__init__(max_cost=self.limit)
        self._window_index: int | None = None
        self._previous_count = 0.0
        self._current_count = 0.0

    def _roll(self, now: float) -> float:
        """Move to the window containing ``now``; return its start time."""
        index = math.floor(now / self.window_s)
        if self._window_index is None or index - self._window_index > 1:
            self._previous_count = 0.0
            self._current_count = 0.0
        elif index == self._window_index + 1:
            self._previous_count = self._current_count
            self._current_count = 0.0
        self._window_index = index
        return index * self.window_s

    def _weighted(self, now: float, window_start: float) -> float:
        overlap = 1.0 - (now - window_start) / self.window_s
        return self._previous_count * overlap + self._current_count

    def _retry_after(self, now: float, window_start: float, amount: float) -> float:
        # Weighted count decays linearly while the previous window slides out;
        # solve for the first instant where ``weighted + amount <= limit``.
        budget = self.limit - amount - self._current_count
        if budget >= 0:
            fraction = 1.0 - budget / self._previous_count
            return window_start + self.window_s * fraction - now
        # Not enough room before the window ends: the current count becomes
        # the previous one and must itself decay.
        next_start = window_start + self.window_s
        fraction = 1.0 - (self.limit - amount) / self._current_count
        return next_start + self.window_s * fraction - now

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        now, amount = self._advance(timestamp, cost)
        window_start = self._roll(now)
        weighted = self._weighted(now, window_start)

        if weighted + amount <= self.limit + _EPSILON:
            self._current_count += amount
            remaining = max(0.0, self.limit - weighted - amount)
            return Decision(now, True, 0.0, remaining)
        retry_after = self._retry_after(now, window_start, amount)
        return Decision(now, False, retry_after, max(0.0, self.limit - weighted))


def simulate(
    limiter: _Limiter,
    timestamps: Iterable[float],
    cost: float = 1.0,
) -> SimulationResult:
    """Replay ``timestamps`` through ``limiter`` and collect decisions.

    The whole trace is validated before any request is applied, so an invalid
    trace raises ``ValueError`` without mutating the limiter.
    """
    trace = [_finite("timestamp", value) for value in timestamps]
    previous = limiter.last_timestamp
    for now in trace:
        if previous is not None and now < previous:
            raise ValueError("timestamps must be non-decreasing")
        previous = now
    _positive("cost", cost)

    decisions = tuple(limiter.request(now, cost) for now in trace)
    allowed = sum(1 for decision in decisions if decision.allowed)
    rejected = len(decisions) - allowed
    return SimulationResult(
        decisions=decisions,
        total=len(decisions),
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / len(decisions) if decisions else 0.0,
        max_retry_after_s=max(
            (decision.retry_after_s for decision in decisions), default=0.0
        ),
    )
