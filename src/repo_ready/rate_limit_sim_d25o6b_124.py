"""Deterministic token-bucket and sliding-window-counter rate-limit simulators.

Both limiters are driven purely by caller-supplied float timestamps (seconds);
they never read the wall clock, so a trace always produces the same decisions.
Invalid parameters and non-monotonic timestamps fail closed with ``ValueError``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Protocol, Sequence, Tuple, Union

# Absorbs float rounding in refill arithmetic (e.g. 3 * 0.1 != 0.3).
_EPSILON = 1e-9

TraceEntry = Union[float, Tuple[float, float]]


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request against a limiter."""

    timestamp: float
    cost: float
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
    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision: ...


def _require_positive(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return float(value)


def _require_timestamp(timestamp: float, last: float | None) -> float:
    if isinstance(timestamp, bool) or not isinstance(timestamp, (int, float)):
        raise ValueError(f"timestamp must be a number, got {timestamp!r}")
    if not math.isfinite(timestamp):
        raise ValueError(f"timestamp must be finite, got {timestamp!r}")
    if last is not None and timestamp < last:
        raise ValueError(f"timestamps must be non-decreasing: {timestamp!r} < {last!r}")
    return float(timestamp)


class TokenBucket:
    """Token bucket holding up to ``capacity`` tokens, refilled at ``rate`` tokens/s."""

    def __init__(self, rate: float, capacity: float, initial_tokens: float | None = None) -> None:
        self.rate = _require_positive("rate", rate)
        self.capacity = _require_positive("capacity", capacity)
        if initial_tokens is None:
            self._tokens = self.capacity
        else:
            if isinstance(initial_tokens, bool) or not isinstance(initial_tokens, (int, float)):
                raise ValueError(f"initial_tokens must be a number, got {initial_tokens!r}")
            if not 0 <= initial_tokens <= self.capacity:
                raise ValueError("initial_tokens must be between 0 and capacity")
            self._tokens = float(initial_tokens)
        self._last: float | None = None

    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        cost = _require_positive("cost", cost)
        if cost > self.capacity:
            raise ValueError(f"cost {cost!r} exceeds capacity {self.capacity!r}")
        now = _require_timestamp(timestamp, self._last)
        if self._last is not None:
            self._tokens = min(self.capacity, self._tokens + (now - self._last) * self.rate)
        self._last = now

        if self._tokens + _EPSILON >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(now, cost, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate
        return Decision(now, cost, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter allowing ``limit`` units per ``window_s`` seconds.

    The request count of the previous fixed window is weighted by how much of it
    still overlaps the sliding window ending at the current timestamp.
    """

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _require_positive("limit", limit)
        self.window_s = _require_positive("window_s", window_s)
        self._window_index: int | None = None
        self._previous = 0.0
        self._current = 0.0
        self._last: float | None = None

    def _advance(self, now: float) -> float:
        """Roll the fixed windows forward to ``now`` and return the window start."""
        index = math.floor(now / self.window_s)
        if self._window_index is not None and index != self._window_index:
            self._previous = self._current if index == self._window_index + 1 else 0.0
            self._current = 0.0
        self._window_index = index
        return index * self.window_s

    def _estimate(self, elapsed_fraction: float) -> float:
        return self._previous * (1.0 - elapsed_fraction) + self._current

    def _retry_after(self, now: float, cost: float, window_start: float) -> float:
        headroom = self.limit - cost
        elapsed = now - window_start
        if self._current <= headroom:
            # Wait inside the current window for the previous window's weight to decay.
            needed_fraction = 1.0 - (headroom - self._current) / self._previous
            return max(0.0, needed_fraction * self.window_s - elapsed)
        # Wait for the next window, where the current count becomes the decaying one.
        needed_fraction = max(0.0, 1.0 - headroom / self._current)
        return (self.window_s - elapsed) + needed_fraction * self.window_s

    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        cost = _require_positive("cost", cost)
        if cost > self.limit:
            raise ValueError(f"cost {cost!r} exceeds limit {self.limit!r}")
        now = _require_timestamp(timestamp, self._last)
        self._last = now
        window_start = self._advance(now)
        estimate = self._estimate((now - window_start) / self.window_s)

        if estimate + cost <= self.limit + _EPSILON:
            self._current += cost
            return Decision(now, cost, True, 0.0, max(0.0, self.limit - estimate - cost))
        retry_after = self._retry_after(now, cost, window_start)
        return Decision(now, cost, False, retry_after, max(0.0, self.limit - estimate))


def _normalize_trace(trace: Iterable[TraceEntry]) -> Sequence[Tuple[float, float]]:
    entries = []
    last: float | None = None
    for entry in trace:
        if isinstance(entry, tuple):
            if len(entry) != 2:
                raise ValueError(f"trace entries must be timestamp or (timestamp, cost), got {entry!r}")
            timestamp, cost = entry
        else:
            timestamp, cost = entry, 1.0
        last = _require_timestamp(timestamp, last)
        entries.append((last, _require_positive("cost", cost)))
    return entries


def simulate(limiter: Limiter, trace: Iterable[TraceEntry]) -> SimulationResult:
    """Replay ``trace`` against ``limiter`` and collect decisions and stats.

    Each trace entry is a timestamp (cost 1) or a ``(timestamp, cost)`` pair.
    The whole trace is validated before any request is applied.
    """
    decisions = tuple(limiter.acquire(timestamp, cost) for timestamp, cost in _normalize_trace(trace))
    allowed = sum(1 for decision in decisions if decision.allowed)
    total = len(decisions)
    rejected = total - allowed
    return SimulationResult(
        decisions=decisions,
        total=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / total if total else 0.0,
        max_retry_after_s=max((decision.retry_after_s for decision in decisions), default=0.0),
    )
