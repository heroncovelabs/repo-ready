"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven purely by caller-supplied float
timestamps (seconds) so simulations are reproducible and never consult the
wall clock:

* :class:`TokenBucket` refills continuously at ``rate_per_s`` up to
  ``capacity`` tokens; a request is allowed when enough tokens are available.
* :class:`SlidingWindowCounter` approximates a sliding window by weighting the
  previous fixed window's count by how much of it still overlaps the sliding
  window, plus the current window's count.

:func:`simulate` replays a request trace against a limiter and returns the
per-request decisions together with aggregate rejection statistics.

Invalid parameters and non-monotonic timestamps fail closed with
``ValueError`` before any limiter state is changed.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

# Tolerance for float drift so that e.g. ten refills of 0.1 tokens count as 1.
_EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request.

    ``retry_after_s`` is ``0.0`` for allowed requests, otherwise the minimum
    wait before the same request would be allowed.  ``remaining`` is the
    capacity left after the decision (tokens for a bucket, request budget for
    a sliding window).
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions and aggregate rejection statistics for a trace."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    denied: int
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


class _Limiter:
    """Shared timestamp bookkeeping for the concrete limiters."""

    def __init__(self) -> None:
        self._last_timestamp: float | None = None

    def _advance(self, timestamp: float) -> float:
        now = _timestamp(timestamp)
        if self._last_timestamp is not None and now < self._last_timestamp:
            raise ValueError("timestamps must be non-decreasing")
        self._last_timestamp = now
        return now

    def check_cost(self, cost: float) -> float:
        """Validate ``cost`` against this limiter and return it as a float."""
        raise NotImplementedError

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Decide whether a request of ``cost`` units at ``timestamp`` is allowed."""
        raise NotImplementedError


class TokenBucket(_Limiter):
    """Token bucket holding up to ``capacity`` tokens, refilled at ``rate_per_s``.

    The bucket starts full unless ``initial_tokens`` is given.
    """

    def __init__(
        self,
        rate_per_s: float,
        capacity: float,
        initial_tokens: float | None = None,
    ) -> None:
        super().__init__()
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
        self.tokens = tokens

    def check_cost(self, cost: float) -> float:
        value = _positive("cost", cost)
        if value > self.capacity:
            raise ValueError("cost must not exceed capacity")
        return value

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        needed = self.check_cost(cost)
        previous = self._last_timestamp
        now = self._advance(timestamp)
        if previous is not None:
            elapsed = now - previous
            self.tokens = min(self.capacity, self.tokens + elapsed * self.rate_per_s)
        if self.tokens + _EPSILON >= needed:
            self.tokens = max(0.0, self.tokens - needed)
            return Decision(now, True, 0.0, self.tokens)
        retry_after = (needed - self.tokens) / self.rate_per_s
        return Decision(now, False, retry_after, self.tokens)


class SlidingWindowCounter(_Limiter):
    """Sliding-window counter allowing ``limit`` units per ``window_s`` seconds.

    Windows are aligned to multiples of ``window_s`` starting at ``0.0``.  The
    effective count at time ``t`` is ``previous * (1 - f) + current`` where
    ``f`` is the elapsed fraction of the current fixed window.
    """

    def __init__(self, limit: float, window_s: float) -> None:
        super().__init__()
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        self._window_index: int | None = None
        self._previous = 0.0
        self._current = 0.0

    def check_cost(self, cost: float) -> float:
        value = _positive("cost", cost)
        if value > self.limit:
            raise ValueError("cost must not exceed limit")
        return value

    def _roll(self, now: float) -> None:
        index = math.floor(now / self.window_s)
        if self._window_index is None or index - self._window_index > 1:
            self._previous = 0.0
            self._current = 0.0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0.0
        self._window_index = index

    def _weighted(self, now: float) -> float:
        assert self._window_index is not None
        window_start = self._window_index * self.window_s
        fraction = (now - window_start) / self.window_s
        return self._previous * (1.0 - fraction) + self._current

    def _retry_after(self, now: float, needed: float) -> float:
        assert self._window_index is not None
        window_start = self._window_index * self.window_s
        budget = self.limit - self._current - needed
        if budget >= 0:
            # The previous window's weight decays enough within this window.
            wait_until = window_start + self.window_s * (1.0 - budget / self._previous)
        else:
            # Only the next window, where today's count becomes the decaying
            # previous count, can admit the request.
            next_start = window_start + self.window_s
            fraction = max(0.0, 1.0 - (self.limit - needed) / self._current)
            wait_until = next_start + self.window_s * fraction
        return max(0.0, wait_until - now)

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        needed = self.check_cost(cost)
        now = self._advance(timestamp)
        self._roll(now)
        weighted = self._weighted(now)
        if weighted + needed <= self.limit + _EPSILON:
            self._current += needed
            return Decision(now, True, 0.0, max(0.0, self.limit - weighted - needed))
        retry_after = self._retry_after(now, needed)
        return Decision(now, False, retry_after, max(0.0, self.limit - weighted))


def simulate(
    limiter: TokenBucket | SlidingWindowCounter,
    timestamps: Iterable[float],
    cost: float = 1.0,
) -> SimulationResult:
    """Replay ``timestamps`` against ``limiter`` and collect its decisions.

    The whole trace and ``cost`` are validated before the limiter is touched:
    non-finite or decreasing timestamps (including any earlier than the
    limiter's last request) raise ``ValueError``.
    """
    trace = [_timestamp(value) for value in timestamps]
    limiter.check_cost(cost)
    floor = limiter._last_timestamp
    for value in trace:
        if floor is not None and value < floor:
            raise ValueError("trace timestamps must be non-decreasing")
        floor = value

    decisions = tuple(limiter.request(value, cost) for value in trace)
    allowed = sum(1 for decision in decisions if decision.allowed)
    denied = len(decisions) - allowed
    return SimulationResult(
        decisions=decisions,
        total=len(decisions),
        allowed=allowed,
        denied=denied,
        rejection_rate=denied / len(decisions) if decisions else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
