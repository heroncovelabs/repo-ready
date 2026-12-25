"""Deterministic rate-limit simulators for API quota planning.

Two classic limiters are provided, both driven purely by explicit float
timestamps (seconds) supplied by the caller, so results never depend on the
wall clock and are reproducible across runs:

* :class:`TokenBucket` refills ``rate_per_s`` tokens per second up to
  ``capacity`` and spends ``cost`` tokens per admitted request, which lets it
  absorb bursts of up to ``capacity`` requests.
* :class:`SlidingWindowCounter` approximates a rolling window by weighting the
  previous fixed window's count by how much of it still overlaps the rolling
  window, admitting a request while that estimate plus ``cost`` stays within
  ``limit``.

:func:`simulate` replays a trace of request timestamps through a limiter and
returns per-request decisions (allowed, ``retry_after_s``, remaining quota)
plus aggregate rejection statistics.

Invalid parameters and non-monotonic or non-finite timestamps raise
``ValueError`` before any limiter state changes (fail-closed).
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

# Absorbs float rounding so that retrying exactly ``retry_after_s`` later
# is admitted instead of falling a few ULPs short.
_EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request.

    ``retry_after_s`` is ``0.0`` for admitted requests; for rejected ones it is
    the minimum wait after which the same request would be admitted, assuming
    no other traffic.  ``remaining`` is the quota left after the decision.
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
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


def _positive(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return value


def _timestamp(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("timestamp must be finite")
    return value


class _Limiter:
    """Shared timestamp and cost validation for the concrete limiters."""

    _max_cost: float

    def __init__(self) -> None:
        self._last_t: float | None = None

    @property
    def last_timestamp(self) -> float | None:
        return self._last_t

    def _check(self, t: float, cost: float) -> tuple[float, float]:
        t = _timestamp(t)
        cost = _positive("cost", cost)
        if cost > self._max_cost:
            raise ValueError("cost exceeds limiter capacity and can never be admitted")
        if self._last_t is not None and t < self._last_t:
            raise ValueError("timestamps must be non-decreasing")
        return t, cost

    def allow(self, t: float, cost: float = 1.0) -> Decision:
        raise NotImplementedError


class TokenBucket(_Limiter):
    """Token bucket holding at most ``capacity`` tokens, refilled continuously.

    The bucket starts full unless ``initial_tokens`` is given.
    """

    def __init__(
        self, rate_per_s: float, capacity: float, initial_tokens: float | None = None
    ) -> None:
        super().__init__()
        self.rate_per_s = _positive("rate_per_s", rate_per_s)
        self.capacity = _positive("capacity", capacity)
        self._max_cost = self.capacity
        if initial_tokens is None:
            self._tokens = self.capacity
        else:
            if isinstance(initial_tokens, bool) or not isinstance(initial_tokens, (int, float)):
                raise ValueError("initial_tokens must be a number")
            if not 0 <= initial_tokens <= self.capacity:
                raise ValueError("initial_tokens must be between 0 and capacity")
            self._tokens = float(initial_tokens)

    def allow(self, t: float, cost: float = 1.0) -> Decision:
        t, cost = self._check(t, cost)
        if self._last_t is not None:
            refill = (t - self._last_t) * self.rate_per_s
            self._tokens = min(self.capacity, self._tokens + refill)
        self._last_t = t

        if self._tokens + _EPSILON >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(t, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(t, False, retry_after, self._tokens)


class SlidingWindowCounter(_Limiter):
    """Sliding-window counter admitting at most ``limit`` per ``window_s``.

    Fixed windows are aligned to multiples of ``window_s``.  At time ``t`` the
    rolling usage estimate is ``previous * (1 - elapsed / window_s) + current``
    where ``elapsed`` is the time since the current fixed window started.
    """

    def __init__(self, limit: float, window_s: float) -> None:
        super().__init__()
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        self._max_cost = self.limit
        self._window_index: int | None = None
        self._window_start: float | None = None
        self._current = 0.0
        self._previous = 0.0

    def _advance(self, t: float) -> None:
        index = math.floor(t / self.window_s)
        if self._window_index is not None and index > self._window_index:
            self._previous = self._current if index == self._window_index + 1 else 0.0
            self._current = 0.0
        self._window_index = index
        self._window_start = index * self.window_s

    def _estimate(self, t: float) -> float:
        assert self._window_start is not None
        fraction = min(1.0, (t - self._window_start) / self.window_s)
        return self._previous * (1.0 - fraction) + self._current

    def allow(self, t: float, cost: float = 1.0) -> Decision:
        t, cost = self._check(t, cost)
        self._advance(t)
        self._last_t = t

        estimate = self._estimate(t)
        if estimate + cost <= self.limit + _EPSILON:
            self._current += cost
            return Decision(t, True, 0.0, max(0.0, self.limit - estimate - cost))
        return Decision(t, False, self._retry_after(t, cost), max(0.0, self.limit - estimate))

    def _retry_after(self, t: float, cost: float) -> float:
        assert self._window_start is not None
        headroom = self.limit - cost
        if self._current > headroom:
            # The current window alone is too full; wait for it to become the
            # previous window and decay until ``current * (1 - f) <= headroom``.
            fraction = max(0.0, 1.0 - headroom / self._current)
            target = self._window_start + self.window_s * (1.0 + fraction)
        else:
            # Only the previous window's weighted share must decay.
            fraction = 1.0 - (headroom - self._current) / self._previous
            target = self._window_start + self.window_s * fraction
        return max(0.0, target - t)


def simulate(limiter: _Limiter, timestamps: Iterable[float], cost: float = 1.0) -> SimulationResult:
    """Replay ``timestamps`` through ``limiter`` and summarize the decisions.

    The whole trace is validated before the limiter is touched, so a
    non-monotonic or non-finite timestamp leaves the limiter unchanged.
    """
    trace = [_timestamp(t) for t in timestamps]
    previous = limiter.last_timestamp
    for t in trace:
        if previous is not None and t < previous:
            raise ValueError("trace timestamps must be non-decreasing")
        previous = t

    decisions = tuple(limiter.allow(t, cost) for t in trace)
    total = len(decisions)
    allowed = sum(1 for d in decisions if d.allowed)
    rejected = total - allowed
    return SimulationResult(
        decisions=decisions,
        total=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / total if total else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
