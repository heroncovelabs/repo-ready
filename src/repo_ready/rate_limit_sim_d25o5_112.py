"""Deterministic rate-limit simulators for API quota planning.

Two classic limiters are modelled:

* :class:`TokenBucket` refills ``rate_per_s`` tokens per second up to
  ``capacity``; each request spends ``cost`` tokens, so bursts up to the
  capacity are absorbed and the long-run throughput is bounded by the rate.
* :class:`SlidingWindowCounter` approximates a sliding window by weighting
  the previous fixed window's count by the fraction of it still inside the
  sliding window, plus the current window's count.

Both limiters are driven solely by explicit float timestamps (seconds) passed
by the caller; no wall clock is read, so a given trace always yields the same
decisions.  Timestamps must be finite and non-decreasing.  Invalid parameters
or traces raise ``ValueError`` before any state is changed.

:func:`simulate` replays a trace through a limiter and returns per-request
decisions together with aggregate rejection statistics.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

# Absorbs float rounding so a request retried exactly ``retry_after_s`` later
# is admitted rather than denied by a vanishing margin.
_EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``remaining`` is the capacity left after the decision (tokens for a
    bucket, request slots for a window).  ``retry_after_s`` is ``0.0`` when
    allowed, otherwise the wait until the same request would be admitted
    assuming no other traffic.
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
        return now

    def check_cost(self, cost: float) -> float:
        raise NotImplementedError

    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        raise NotImplementedError


class TokenBucket(_Limiter):
    """Token bucket holding up to ``capacity`` tokens, refilled continuously.

    The bucket starts full unless ``initial_tokens`` is given; refilling is
    measured from the first request's timestamp.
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
            if not math.isfinite(initial_tokens) or not 0 <= initial_tokens <= self.capacity:
                raise ValueError("initial_tokens must be between 0 and capacity")
            tokens = float(initial_tokens)
        self._tokens = tokens

    def check_cost(self, cost: float) -> float:
        cost = _positive("cost", cost)
        if cost > self.capacity:
            raise ValueError("cost must not exceed capacity")
        return cost

    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Spend ``cost`` tokens at ``timestamp`` if available."""
        cost = self.check_cost(cost)
        now = self._advance(timestamp)
        if self._last_timestamp is not None:
            elapsed = now - self._last_timestamp
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate_per_s)
        self._last_timestamp = now

        if self._tokens + _EPSILON >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter(_Limiter):
    """Sliding-window counter allowing ``limit`` units per ``window_s``.

    Windows are aligned to multiples of ``window_s`` from timestamp zero.  The
    estimated load at time ``t`` is ``previous * (1 - f) + current`` where
    ``f`` is the fraction of the current fixed window already elapsed.
    """

    def __init__(self, limit: float, window_s: float) -> None:
        super().__init__()
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        self._window_index: int | None = None
        self._previous = 0.0
        self._current = 0.0

    def check_cost(self, cost: float) -> float:
        cost = _positive("cost", cost)
        if cost > self.limit:
            raise ValueError("cost must not exceed limit")
        return cost

    def _roll(self, now: float) -> None:
        index = math.floor(now / self.window_s)
        if self._window_index is None or index - self._window_index > 1:
            self._previous = 0.0
            self._current = 0.0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0.0
        self._window_index = index

    def _estimate(self, now: float) -> float:
        assert self._window_index is not None
        elapsed = now - self._window_index * self.window_s
        weight = max(0.0, 1.0 - elapsed / self.window_s)
        return self._previous * weight + self._current

    def _retry_after(self, now: float, cost: float) -> float:
        assert self._window_index is not None
        window_start = self._window_index * self.window_s
        budget = self.limit - cost
        if self._current > budget:
            # The current window alone is too full: wait for the next window,
            # where today's count becomes the decaying previous count.
            next_start = window_start + self.window_s
            fraction = max(0.0, 1.0 - budget / self._current)
            return next_start + fraction * self.window_s - now
        # Wait for the previous window's weight to decay enough.
        fraction = 1.0 - (budget - self._current) / self._previous
        return max(0.0, window_start + fraction * self.window_s - now)

    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Count ``cost`` units at ``timestamp`` if the window has room."""
        cost = self.check_cost(cost)
        now = self._advance(timestamp)
        self._roll(now)
        self._last_timestamp = now

        estimate = self._estimate(now)
        if estimate + cost <= self.limit + _EPSILON:
            self._current += cost
            remaining = max(0.0, self.limit - estimate - cost)
            return Decision(now, True, 0.0, remaining)
        remaining = max(0.0, self.limit - estimate)
        return Decision(now, False, self._retry_after(now, cost), remaining)


def simulate(
    limiter: TokenBucket | SlidingWindowCounter,
    trace: Iterable[float | tuple[float, float]],
) -> SimulationResult:
    """Replay ``trace`` through ``limiter`` and summarise the decisions.

    Each trace entry is a timestamp (cost ``1``) or a ``(timestamp, cost)``
    pair.  The whole trace is validated before the limiter is touched, so an
    invalid trace raises ``ValueError`` without consuming quota.
    """
    requests: list[tuple[float, float]] = []
    previous = limiter._last_timestamp
    for entry in trace:
        if isinstance(entry, tuple):
            if len(entry) != 2:
                raise ValueError("trace entries must be timestamp or (timestamp, cost)")
            timestamp, cost = _timestamp(entry[0]), limiter.check_cost(entry[1])
        else:
            timestamp, cost = _timestamp(entry), 1.0
        if previous is not None and timestamp < previous:
            raise ValueError("trace timestamps must be non-decreasing")
        previous = timestamp
        requests.append((timestamp, cost))

    decisions = tuple(limiter.acquire(timestamp, cost) for timestamp, cost in requests)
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
