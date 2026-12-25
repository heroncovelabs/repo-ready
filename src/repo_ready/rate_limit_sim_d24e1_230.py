"""Deterministic token-bucket and sliding-window-counter rate-limit simulators.

Both limiters are driven only by explicit float timestamps (seconds) passed by
the caller; no wall clock is ever read, so a trace replays identically.

- :class:`TokenBucket` holds up to ``capacity`` tokens and refills at
  ``rate`` tokens per second. It starts full, so bursts of up to ``capacity``
  requests are absorbed immediately.
- :class:`SlidingWindowCounter` allows ``limit`` requests per ``window_s``
  seconds. Windows are aligned to multiples of ``window_s`` and the previous
  window's count is weighted by how much of it still overlaps the sliding
  window ending at the request time.

Each request yields a :class:`Decision` with the allow/deny outcome, the
``retry_after_s`` delay after which the same request would be allowed (``0.0``
when allowed), and the ``remaining`` quota after the decision.
:func:`simulate` replays a whole trace and aggregates rejection statistics.

Invalid parameters, costs and non-monotonic timestamps raise ``ValueError``
before any limiter state is changed. Only the Python standard library is used.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

__all__ = ["Decision", "SimulationResult", "SlidingWindowCounter", "TokenBucket", "simulate"]

# Tolerance for float comparisons so that accumulated refill rounding errors
# never deny a request that exact arithmetic would allow.
_EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of one request."""

    timestamp: float
    cost: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions of a trace and aggregate rejection statistics."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


def _positive(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return float(value)


def _timestamp(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"timestamp must be a number, got {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"timestamp must be finite, got {value!r}")
    return float(value)


def _check_monotonic(previous: float | None, timestamp: float) -> None:
    if previous is not None and timestamp < previous:
        raise ValueError(f"timestamp {timestamp!r} precedes previous timestamp {previous!r}")


def _cost(value: float, maximum: float) -> float:
    cost = _positive("cost", value)
    if cost > maximum:
        raise ValueError(f"cost {cost!r} exceeds the limiter maximum {maximum!r} and can never be allowed")
    return cost


class TokenBucket:
    """Token bucket refilling at ``rate`` tokens/s up to ``capacity`` tokens."""

    def __init__(self, rate: float, capacity: float) -> None:
        self.rate = _positive("rate", rate)
        self.capacity = _positive("capacity", capacity)
        self._tokens = self.capacity
        self._last: float | None = None

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Decide a request of ``cost`` tokens arriving at ``timestamp``."""
        now = _timestamp(timestamp)
        _check_monotonic(self._last, now)
        cost = _cost(cost, self.capacity)
        if self._last is not None:
            self._tokens = min(self.capacity, self._tokens + (now - self._last) * self.rate)
        self._last = now
        if self._tokens + _EPSILON >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(now, cost, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate
        return Decision(now, cost, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding window counter allowing ``limit`` requests per ``window_s`` seconds."""

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        self._window: int | None = None
        self._current = 0.0
        self._previous = 0.0
        self._last: float | None = None

    def _advance(self, now: float) -> None:
        window = math.floor(now / self.window_s)
        if self._window is None or window > self._window + 1:
            self._previous = 0.0
            self._current = 0.0
        elif window == self._window + 1:
            self._previous = self._current
            self._current = 0.0
        self._window = window

    def _estimate(self, now: float) -> float:
        assert self._window is not None
        elapsed = (now - self._window * self.window_s) / self.window_s
        return self._previous * (1.0 - elapsed) + self._current

    def _retry_after(self, now: float, cost: float) -> float:
        assert self._window is not None
        if self._current + cost <= self.limit + _EPSILON:
            # Only the previous window's weight blocks the request: wait until
            # enough of it has slid out of the window.
            start = self._window * self.window_s
            fraction = 1.0 - (self.limit - self._current - cost) / self._previous
        else:
            # The current window alone is too full: wait into the next window,
            # where the current count becomes the decaying previous count.
            start = (self._window + 1) * self.window_s
            fraction = max(0.0, 1.0 - (self.limit - cost) / self._current)
        return max(0.0, start + fraction * self.window_s - now)

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Decide a request of ``cost`` units arriving at ``timestamp``."""
        now = _timestamp(timestamp)
        _check_monotonic(self._last, now)
        cost = _cost(cost, self.limit)
        self._advance(now)
        self._last = now
        estimate = self._estimate(now)
        if estimate + cost <= self.limit + _EPSILON:
            self._current += cost
            return Decision(now, cost, True, 0.0, max(0.0, self.limit - estimate - cost))
        retry_after = self._retry_after(now, cost)
        return Decision(now, cost, False, retry_after, max(0.0, self.limit - estimate))


def _normalise_trace(
    trace: Iterable[float | tuple[float, float]],
    previous: float | None,
    max_cost: float,
) -> list[tuple[float, float]]:
    events: list[tuple[float, float]] = []
    for item in trace:
        if isinstance(item, Sequence) and not isinstance(item, str):
            if len(item) != 2:
                raise ValueError(f"trace entry must be a timestamp or (timestamp, cost) pair, got {item!r}")
            timestamp, cost = item
        else:
            timestamp, cost = item, 1.0
        now = _timestamp(timestamp)
        _check_monotonic(previous, now)
        events.append((now, _cost(cost, max_cost)))
        previous = now
    return events


def simulate(
    limiter: TokenBucket | SlidingWindowCounter,
    trace: Iterable[float | tuple[float, float]],
) -> SimulationResult:
    """Replay ``trace`` through ``limiter`` and aggregate the decisions.

    Each trace entry is a timestamp (cost ``1.0``) or a ``(timestamp, cost)``
    pair. The whole trace is validated before the limiter is touched, so an
    invalid trace leaves the limiter unchanged.
    """
    max_cost = limiter.capacity if isinstance(limiter, TokenBucket) else limiter.limit
    events = _normalise_trace(trace, limiter._last, max_cost)
    decisions = tuple(limiter.request(timestamp, cost) for timestamp, cost in events)
    allowed = sum(1 for decision in decisions if decision.allowed)
    rejected = len(decisions) - allowed
    return SimulationResult(
        decisions=decisions,
        total=len(decisions),
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / len(decisions) if decisions else 0.0,
        max_retry_after_s=max((decision.retry_after_s for decision in decisions), default=0.0),
    )
