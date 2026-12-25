"""Deterministic token-bucket and sliding-window-counter rate-limit simulators.

Both limiters are driven entirely by caller-supplied float timestamps (seconds);
nothing here reads the wall clock, so a given trace always yields the same
decisions. Invalid parameters and non-monotonic timestamps raise ``ValueError``
before any limiter state is changed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Protocol, Tuple

# Tolerance for float comparisons so that retrying exactly ``retry_after_s``
# later is allowed despite rounding in the refill arithmetic.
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
    """Per-request decisions plus aggregate rejection statistics."""

    decisions: Tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


class Limiter(Protocol):
    def check_timestamps(self, timestamps: Iterable[float]) -> None: ...

    def request(self, timestamp: float, cost: float = 1.0) -> Decision: ...


def _require_positive(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return float(value)


def _require_timestamp(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"timestamp must be a number, got {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"timestamp must be finite, got {value!r}")
    return float(value)


class _MonotonicClock:
    """Tracks the last seen timestamp and rejects time going backwards."""

    def __init__(self) -> None:
        self._last: float | None = None

    def check_timestamps(self, timestamps: Iterable[float]) -> None:
        last = self._last
        for raw in timestamps:
            timestamp = _require_timestamp(raw)
            if last is not None and timestamp < last:
                raise ValueError(f"timestamps must be non-decreasing: {timestamp} < {last}")
            last = timestamp

    def _advance(self, raw: float) -> float:
        self.check_timestamps([raw])
        self._last = float(raw)
        return self._last


class TokenBucket(_MonotonicClock):
    """Bucket holding up to ``capacity`` tokens, refilled at ``rate_per_s``."""

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        super().__init__()
        self.rate_per_s = _require_positive("rate_per_s", rate_per_s)
        self.capacity = _require_positive("capacity", capacity)
        self._tokens = self.capacity

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        cost = _require_positive("cost", cost)
        if cost > self.capacity:
            raise ValueError(f"cost {cost} exceeds capacity {self.capacity}")
        previous = self._last
        now = self._advance(timestamp)
        if previous is not None:
            refill = (now - previous) * self.rate_per_s
            self._tokens = min(self.capacity, self._tokens + refill)

        if self._tokens + _EPSILON >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter(_MonotonicClock):
    """Approximate sliding window: weights the previous fixed window's count
    by its overlap with the trailing ``window_s`` interval."""

    def __init__(self, limit: float, window_s: float) -> None:
        super().__init__()
        self.limit = _require_positive("limit", limit)
        self.window_s = _require_positive("window_s", window_s)
        self._window_start: float | None = None
        self._current = 0.0
        self._previous = 0.0

    def _roll(self, now: float) -> None:
        if self._window_start is None:
            self._window_start = math.floor(now / self.window_s) * self.window_s
            return
        elapsed_windows = math.floor((now - self._window_start) / self.window_s)
        if elapsed_windows >= 1:
            self._previous = self._current if elapsed_windows == 1 else 0.0
            self._current = 0.0
            self._window_start += elapsed_windows * self.window_s

    def _estimate(self, now: float) -> float:
        assert self._window_start is not None
        overlap = 1.0 - (now - self._window_start) / self.window_s
        return self._previous * overlap + self._current

    def _retry_after(self, now: float, cost: float) -> float:
        assert self._window_start is not None
        available = self.limit - self._current - cost
        if available >= 0:
            # Wait for the previous window's weight to decay within this window.
            fraction = 1.0 - available / self._previous
            return max(0.0, self._window_start + fraction * self.window_s - now)
        # Wait until the next window, where the current count becomes "previous".
        fraction = max(0.0, 1.0 - (self.limit - cost) / self._current)
        next_start = self._window_start + self.window_s
        return next_start + fraction * self.window_s - now

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        cost = _require_positive("cost", cost)
        if cost > self.limit:
            raise ValueError(f"cost {cost} exceeds limit {self.limit}")
        now = self._advance(timestamp)
        self._roll(now)

        estimate = self._estimate(now)
        if estimate + cost <= self.limit + _EPSILON:
            self._current += cost
            remaining = max(0.0, self.limit - estimate - cost)
            return Decision(now, True, 0.0, remaining)
        remaining = max(0.0, self.limit - estimate)
        return Decision(now, False, self._retry_after(now, cost), remaining)


def simulate(limiter: Limiter, timestamps: Iterable[float], cost: float = 1.0) -> SimulationResult:
    """Replay a request trace through ``limiter`` and aggregate the outcomes.

    The whole trace is validated before the limiter is touched, so an invalid
    trace leaves the limiter state unchanged.
    """
    trace = list(timestamps)
    limiter.check_timestamps(trace)
    _require_positive("cost", cost)

    decisions = tuple(limiter.request(timestamp, cost) for timestamp in trace)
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
