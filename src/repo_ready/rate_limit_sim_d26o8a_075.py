"""Deterministic token-bucket and sliding-window-counter rate-limit simulators.

Both limiters are driven purely by explicit float timestamps (seconds); no
wall-clock calls are made, so identical traces always yield identical results.

``TokenBucket`` refills ``rate_per_s`` tokens per second up to ``capacity`` and
admits a request when enough tokens are available.  ``SlidingWindowCounter``
uses the classic two-window approximation: the previous fixed window's count is
weighted by how much of it still overlaps the sliding window ending at the
request time.

``simulate`` replays a trace of timestamps through a limiter and returns the
per-request decisions together with aggregate rejection statistics.  Invalid
parameters and non-monotonic or non-finite timestamps fail closed with
``ValueError`` before any limiter state is mutated.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

# Absorbs float rounding so that retrying exactly at ``t + retry_after_s``
# is admitted.
_EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request.

    ``retry_after_s`` is 0.0 for allowed requests; for denied ones it is the
    shortest wait after which the same request would be admitted, assuming no
    other traffic.  ``remaining`` is the capacity left after the decision.
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
    """Result of :func:`simulate`."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    denied: int
    rejection_rate: float
    max_retry_after_s: float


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


class TokenBucket:
    """Token bucket that starts full and refills continuously."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        self.rate_per_s = _require_positive("rate_per_s", rate_per_s)
        self.capacity = _require_positive("capacity", capacity)
        self._tokens = self.capacity
        self._last_t: float | None = None

    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        t = _require_timestamp(timestamp)
        cost = _require_positive("cost", cost)
        if cost > self.capacity:
            raise ValueError("cost must not exceed capacity")
        if self._last_t is not None and t < self._last_t:
            raise ValueError("timestamps must be non-decreasing")

        if self._last_t is not None:
            elapsed = t - self._last_t
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate_per_s)
        self._last_t = t

        if self._tokens + _EPSILON >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(t, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(t, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter over fixed windows aligned at multiples of ``window_s``."""

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _require_positive("limit", limit)
        self.window_s = _require_positive("window_s", window_s)
        self._window_index: int | None = None
        self._prev_count = 0.0
        self._curr_count = 0.0
        self._last_t: float | None = None

    def _advance(self, t: float) -> None:
        index = math.floor(t / self.window_s)
        if self._window_index is None or index - self._window_index > 1:
            self._prev_count = 0.0
            self._curr_count = 0.0
        elif index == self._window_index + 1:
            self._prev_count = self._curr_count
            self._curr_count = 0.0
        self._window_index = index

    def _estimate(self, t: float) -> float:
        assert self._window_index is not None
        elapsed = t - self._window_index * self.window_s
        weight = max(0.0, 1.0 - elapsed / self.window_s)
        return self._prev_count * weight + self._curr_count

    def _retry_after(self, t: float, cost: float) -> float:
        assert self._window_index is not None
        window_start = self._window_index * self.window_s
        if self._curr_count + cost <= self.limit + _EPSILON:
            # Admissible later in this window once the previous window's
            # weight has decayed enough (or at the next boundary at the latest).
            allowed_weight = (self.limit - self._curr_count - cost) / self._prev_count
            target = window_start + self.window_s * (1.0 - allowed_weight)
        else:
            # The current window's count becomes the decaying previous count
            # of the next window.
            allowed_weight = (self.limit - cost) / self._curr_count
            target = window_start + self.window_s * (2.0 - allowed_weight)
        return max(0.0, target - t)

    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        t = _require_timestamp(timestamp)
        cost = _require_positive("cost", cost)
        if cost > self.limit:
            raise ValueError("cost must not exceed limit")
        if self._last_t is not None and t < self._last_t:
            raise ValueError("timestamps must be non-decreasing")

        self._advance(t)
        self._last_t = t
        estimate = self._estimate(t)
        if estimate + cost <= self.limit + _EPSILON:
            self._curr_count += cost
            remaining = max(0.0, self.limit - estimate - cost)
            return Decision(t, True, 0.0, remaining)
        remaining = max(0.0, self.limit - estimate)
        return Decision(t, False, self._retry_after(t, cost), remaining)


def simulate(
    limiter: TokenBucket | SlidingWindowCounter,
    timestamps: Sequence[float],
    *,
    cost: float = 1.0,
) -> SimulationResult:
    """Replay ``timestamps`` through ``limiter`` and collect decisions.

    The whole trace is validated before the limiter is touched, so an invalid
    trace raises ``ValueError`` without consuming any capacity.
    """
    _require_positive("cost", cost)
    trace = [_require_timestamp(t) for t in timestamps]
    if any(later < earlier for earlier, later in zip(trace, trace[1:])):
        raise ValueError("timestamps must be non-decreasing")

    decisions = tuple(limiter.acquire(t, cost) for t in trace)
    allowed = sum(1 for d in decisions if d.allowed)
    denied = len(decisions) - allowed
    return SimulationResult(
        decisions=decisions,
        total=len(decisions),
        allowed=allowed,
        denied=denied,
        rejection_rate=denied / len(decisions) if decisions else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
