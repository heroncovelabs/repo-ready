"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven purely by explicit float timestamps
(seconds) so simulations are reproducible and never consult a wall clock:

* :class:`TokenBucket` refills ``rate_per_s`` tokens per second up to
  ``capacity`` and spends ``cost`` tokens per allowed request, so bursts up to
  ``capacity`` are absorbed.
* :class:`SlidingWindowCounter` approximates a sliding window of ``window_s``
  seconds by weighting the previous fixed window's count by the fraction of it
  still overlapping the sliding window, plus the current window's count.

:func:`simulate` replays a trace of request timestamps through a limiter and
returns per-request decisions with aggregate rejection statistics.  Invalid
parameters and non-monotonic timestamps raise ``ValueError`` before any
limiter state changes.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

# Absorbs float rounding in refill arithmetic, e.g. ten 0.1 s refills at
# 1 token/s summing to 0.9999999999999999 tokens.
_EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request against a limiter."""

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions plus aggregate rejection statistics."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    denied: int
    rejection_rate: float
    max_retry_after_s: float


def _positive(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return number


def _timestamp(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("timestamp must be finite")
    return number


class TokenBucket:
    """Token-bucket limiter; starts full unless ``initial_tokens`` is given."""

    def __init__(
        self, rate_per_s: float, capacity: float, initial_tokens: float | None = None
    ) -> None:
        self.rate_per_s = _positive("rate_per_s", rate_per_s)
        self.capacity = _positive("capacity", capacity)
        if initial_tokens is None:
            tokens = self.capacity
        else:
            if isinstance(initial_tokens, bool) or not isinstance(initial_tokens, (int, float)):
                raise ValueError("initial_tokens must be a number")
            tokens = float(initial_tokens)
            if not 0 <= tokens <= self.capacity:
                raise ValueError("initial_tokens must be between 0 and capacity")
        self._tokens = tokens
        self._last: float | None = None

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Decide one request of ``cost`` tokens at ``timestamp``."""
        now = _timestamp(timestamp)
        cost = _positive("cost", cost)
        if cost > self.capacity:
            raise ValueError("cost must not exceed capacity")
        if self._last is not None and now < self._last:
            raise ValueError("timestamps must be non-decreasing")
        if self._last is not None:
            elapsed = now - self._last
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate_per_s)
        self._last = now
        if self._tokens + _EPSILON >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window-counter limiter allowing ``limit`` units per ``window_s``."""

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        self._window_index: int | None = None
        self._current = 0.0
        self._previous = 0.0
        self._last: float | None = None

    def _advance(self, now: float) -> None:
        index = math.floor(now / self.window_s)
        if self._window_index is None or index > self._window_index + 1:
            self._previous = 0.0
            self._current = 0.0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0.0
        self._window_index = index

    def _estimate(self, now: float) -> float:
        window_start = self._window_index * self.window_s
        overlap = 1.0 - (now - window_start) / self.window_s
        return self._previous * overlap + self._current

    def _retry_after(self, now: float, cost: float) -> float:
        window_start = self._window_index * self.window_s
        headroom = self.limit - self._current - cost
        if headroom >= 0 and self._previous > 0:
            # The previous window's weight decays enough within this window.
            fraction = 1.0 - headroom / self._previous
            return max(0.0, window_start + fraction * self.window_s - now)
        # Wait into the next window, where the current count becomes previous.
        fraction = 0.0
        if self._current > 0:
            fraction = max(0.0, 1.0 - (self.limit - cost) / self._current)
        return window_start + (1.0 + fraction) * self.window_s - now

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Decide one request of ``cost`` units at ``timestamp``."""
        now = _timestamp(timestamp)
        cost = _positive("cost", cost)
        if cost > self.limit:
            raise ValueError("cost must not exceed limit")
        if self._last is not None and now < self._last:
            raise ValueError("timestamps must be non-decreasing")
        self._last = now
        self._advance(now)
        estimate = self._estimate(now)
        if estimate + cost <= self.limit + _EPSILON:
            self._current += cost
            remaining = max(0.0, self.limit - estimate - cost)
            return Decision(now, True, 0.0, remaining)
        remaining = max(0.0, self.limit - estimate)
        return Decision(now, False, self._retry_after(now, cost), remaining)


def simulate(
    limiter: TokenBucket | SlidingWindowCounter,
    timestamps: Iterable[float],
    cost: float = 1.0,
) -> SimulationResult:
    """Replay request ``timestamps`` through ``limiter`` and summarize.

    The whole trace is validated first, so a non-monotonic or non-finite
    timestamp raises ``ValueError`` without mutating the limiter.
    """
    trace = [_timestamp(value) for value in timestamps]
    if trace and limiter._last is not None and trace[0] < limiter._last:
        raise ValueError("trace starts before the limiter's last timestamp")
    for earlier, later in zip(trace, trace[1:]):
        if later < earlier:
            raise ValueError("trace timestamps must be non-decreasing")
    decisions = tuple(limiter.request(now, cost) for now in trace)
    allowed = sum(1 for decision in decisions if decision.allowed)
    total = len(decisions)
    denied = total - allowed
    return SimulationResult(
        decisions=decisions,
        total=total,
        allowed=allowed,
        denied=denied,
        rejection_rate=denied / total if total else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
