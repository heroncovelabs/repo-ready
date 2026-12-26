"""Deterministic rate-limit simulators for API quotas.

Two classic limiters are modelled, both driven purely by explicit float
timestamps (seconds) supplied by the caller, so simulations are reproducible
and never consult the wall clock:

* :class:`TokenBucket` refills ``rate_per_s`` tokens per second up to
  ``capacity`` and admits a request when enough tokens are available.
* :class:`SlidingWindowCounter` approximates a sliding window by weighting the
  previous fixed window's count by how much of it still overlaps the sliding
  window, and admits a request while the estimate stays within ``limit``.

:func:`simulate` replays a (typically bursty) trace of timestamps against a
limiter and returns per-request decisions plus aggregate rejection stats.

Invalid parameters and non-monotonic timestamps fail closed with
``ValueError``; a trace is validated in full before any request is applied.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

# Tolerance absorbing float rounding in refill and window-weight arithmetic.
_EPS = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request.

    ``remaining`` is the quota left immediately after the decision (tokens for
    a token bucket, ``limit - estimated_count`` for a sliding window).
    ``retry_after_s`` is ``0.0`` when allowed, otherwise the minimum wait
    after which the same request would be admitted if nothing else arrives.
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions and aggregate stats for a simulated trace."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


def _require_positive(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return float(value)


def _require_timestamp(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    if not math.isfinite(value):
        raise ValueError("timestamp must be finite")
    return float(value)


class TokenBucket:
    """Token-bucket limiter; starts full unless ``initial_tokens`` is given."""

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
            if not 0 <= initial_tokens <= self.capacity:
                raise ValueError("initial_tokens must be between 0 and capacity")
            tokens = float(initial_tokens)
        self.tokens = tokens
        self.last_timestamp: float | None = None

    def validate_cost(self, cost: float) -> float:
        cost = _require_positive("cost", cost)
        if cost > self.capacity:
            raise ValueError("cost exceeds capacity and could never be admitted")
        return cost

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        timestamp = _require_timestamp(timestamp)
        cost = self.validate_cost(cost)
        if self.last_timestamp is not None:
            if timestamp < self.last_timestamp:
                raise ValueError("timestamps must be non-decreasing")
            elapsed = timestamp - self.last_timestamp
            self.tokens = min(self.capacity, self.tokens + elapsed * self.rate_per_s)
        self.last_timestamp = timestamp

        if self.tokens + _EPS >= cost:
            self.tokens = max(0.0, self.tokens - cost)
            return Decision(timestamp, True, 0.0, self.tokens)
        retry_after = (cost - self.tokens) / self.rate_per_s
        return Decision(timestamp, False, retry_after, self.tokens)


class SlidingWindowCounter:
    """Sliding-window-counter limiter admitting ``limit`` units per ``window_s``."""

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _require_positive("limit", limit)
        self.window_s = _require_positive("window_s", window_s)
        self.window_index: int | None = None
        self.previous_count = 0.0
        self.current_count = 0.0
        self.last_timestamp: float | None = None

    def validate_cost(self, cost: float) -> float:
        cost = _require_positive("cost", cost)
        if cost > self.limit:
            raise ValueError("cost exceeds limit and could never be admitted")
        return cost

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        timestamp = _require_timestamp(timestamp)
        cost = self.validate_cost(cost)
        if self.last_timestamp is not None and timestamp < self.last_timestamp:
            raise ValueError("timestamps must be non-decreasing")
        self.last_timestamp = timestamp
        self._roll(math.floor(timestamp / self.window_s))

        elapsed = timestamp - self.window_index * self.window_s
        estimated = self._estimate(elapsed)
        if estimated + cost <= self.limit + _EPS:
            self.current_count += cost
            remaining = max(0.0, self.limit - (estimated + cost))
            return Decision(timestamp, True, 0.0, remaining)
        retry_after = self._retry_after(elapsed, cost)
        return Decision(timestamp, False, retry_after, max(0.0, self.limit - estimated))

    def _roll(self, index: int) -> None:
        if self.window_index is None or index > self.window_index + 1:
            self.previous_count = 0.0
            self.current_count = 0.0
        elif index == self.window_index + 1:
            self.previous_count = self.current_count
            self.current_count = 0.0
        self.window_index = index

    def _estimate(self, elapsed: float) -> float:
        weight = max(0.0, 1.0 - elapsed / self.window_s)
        return self.previous_count * weight + self.current_count

    def _retry_after(self, elapsed: float, cost: float) -> float:
        # Within the current window only the previous window's weight decays.
        headroom = self.limit - self.current_count - cost
        if self.previous_count > 0 and headroom >= 0:
            fraction = 1.0 - headroom / self.previous_count
            return max(0.0, fraction * self.window_s - elapsed)
        # Otherwise wait for the next window, where the current count decays.
        until_next = self.window_s - elapsed
        if self.current_count <= 0:
            return until_next
        fraction = max(0.0, 1.0 - (self.limit - cost) / self.current_count)
        return until_next + fraction * self.window_s


def simulate(
    limiter: TokenBucket | SlidingWindowCounter,
    timestamps: Iterable[float],
    cost: float = 1.0,
) -> SimulationResult:
    """Replay ``timestamps`` against ``limiter`` and summarise the decisions.

    The whole trace is validated (finite, non-decreasing, and not earlier than
    the limiter's last seen timestamp) before any request mutates the limiter.
    """
    trace = [_require_timestamp(t) for t in timestamps]
    limiter.validate_cost(cost)
    previous = limiter.last_timestamp
    for timestamp in trace:
        if previous is not None and timestamp < previous:
            raise ValueError("trace timestamps must be non-decreasing")
        previous = timestamp

    decisions = tuple(limiter.request(t, cost) for t in trace)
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
