"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven purely by explicit float timestamps
(seconds) supplied by the caller; nothing here reads the wall clock:

* :class:`TokenBucket` refills ``rate`` tokens per second up to ``capacity``
  and admits a request when enough tokens are available.
* :class:`SlidingWindowCounter` approximates a sliding window by weighting the
  previous fixed window's count by how much of it still overlaps the window
  ending at the request timestamp.

:func:`simulate` replays a request trace through a limiter and returns the
per-request decisions together with aggregate rejection statistics.  Invalid
parameters and non-monotonic timestamps fail closed with :class:`ValueError`.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Union

# Absorbs float rounding so that e.g. ten refills of 0.1 tokens admit a request.
_EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request."""

    timestamp: float
    cost: float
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
        raise ValueError(f"{name} must be a number, got {value!r}")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return float(value)


def _finite(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return float(value)


def _check_monotonic(previous: float | None, now: float) -> None:
    if previous is not None and now < previous:
        raise ValueError(f"timestamps must be non-decreasing: {now!r} < {previous!r}")


class _MonotonicClock:
    """Tracks the last seen timestamp and rejects any that go backwards."""

    def __init__(self) -> None:
        self._last: float | None = None

    def advance(self, timestamp: float) -> tuple[float, float]:
        """Return ``(now, elapsed)``; ``elapsed`` is 0 for the first call."""
        now = _finite("timestamp", timestamp)
        _check_monotonic(self._last, now)
        elapsed = 0.0 if self._last is None else now - self._last
        self._last = now
        return now, elapsed


class TokenBucket:
    """Token-bucket limiter refilling ``rate`` tokens/second up to ``capacity``.

    The bucket starts full unless ``initial_tokens`` is given.
    """

    def __init__(
        self, rate: float, capacity: float, initial_tokens: float | None = None
    ) -> None:
        self.rate = _positive("rate", rate)
        self.capacity = _positive("capacity", capacity)
        if initial_tokens is None:
            tokens = self.capacity
        else:
            tokens = _finite("initial_tokens", initial_tokens)
            if not 0 <= tokens <= self.capacity:
                raise ValueError(
                    f"initial_tokens must be within [0, capacity], got {initial_tokens!r}"
                )
        self._tokens = tokens
        self._clock = _MonotonicClock()

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        cost = _positive("cost", cost)
        if cost > self.capacity:
            raise ValueError(f"cost {cost!r} exceeds capacity {self.capacity!r}")
        now, elapsed = self._clock.advance(timestamp)
        self._tokens = min(self.capacity, self._tokens + elapsed * self.rate)

        if self._tokens + _EPSILON >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(now, cost, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate
        return Decision(now, cost, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window-counter limiter admitting ``limit`` units per ``window_s``.

    The estimated usage at time ``t`` is
    ``previous_count * (1 - elapsed / window_s) + current_count``, where
    ``elapsed`` is the time since the start of the current fixed window.
    """

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        self._clock = _MonotonicClock()
        self._window_index: int | None = None
        self._previous = 0.0
        self._current = 0.0

    def _roll(self, now: float) -> None:
        index = math.floor(now / self.window_s)
        if self._window_index is None or index - self._window_index > 1:
            self._previous = 0.0
            self._current = 0.0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0.0
        self._window_index = index

    def _retry_after(self, elapsed: float, cost: float) -> float:
        # Earliest wait within the current window: shrink the previous weight.
        budget = self.limit - cost - self._current
        if budget >= 0 and self._previous > 0:
            return max(0.0, self.window_s * (1 - budget / self._previous) - elapsed)
        # Otherwise wait for the next window, where the current count decays.
        to_next = self.window_s - elapsed
        budget = self.limit - cost
        if self._current <= budget:
            return to_next
        return to_next + self.window_s * (1 - budget / self._current)

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        cost = _positive("cost", cost)
        if cost > self.limit:
            raise ValueError(f"cost {cost!r} exceeds limit {self.limit!r}")
        now, _ = self._clock.advance(timestamp)

        self._roll(now)
        elapsed = now - self._window_index * self.window_s
        weight = max(0.0, 1 - elapsed / self.window_s)
        estimated = self._previous * weight + self._current

        if estimated + cost <= self.limit + _EPSILON:
            self._current += cost
            remaining = max(0.0, self.limit - estimated - cost)
            return Decision(now, cost, True, 0.0, remaining)
        remaining = max(0.0, self.limit - estimated)
        return Decision(now, cost, False, self._retry_after(elapsed, cost), remaining)


Limiter = Union[TokenBucket, SlidingWindowCounter]
TraceEntry = Union[float, tuple[float, float]]


def simulate(limiter: Limiter, trace: Iterable[TraceEntry]) -> SimulationResult:
    """Replay ``trace`` through ``limiter``.

    Each entry is either a timestamp (cost 1) or a ``(timestamp, cost)`` pair.
    The whole trace is validated before any request is applied, so a
    non-monotonic trace raises without touching the limiter's state.
    """
    requests: list[tuple[float, float]] = []
    for entry in trace:
        if isinstance(entry, tuple):
            if len(entry) != 2:
                raise ValueError(f"trace entry must be (timestamp, cost), got {entry!r}")
            timestamp, cost = entry
        else:
            timestamp, cost = entry, 1.0
        now = _finite("timestamp", timestamp)
        _check_monotonic(requests[-1][0] if requests else None, now)
        requests.append((now, _positive("cost", cost)))

    decisions = [limiter.request(timestamp, cost) for timestamp, cost in requests]

    total = len(decisions)
    allowed = sum(1 for decision in decisions if decision.allowed)
    rejected = total - allowed
    return SimulationResult(
        decisions=tuple(decisions),
        total=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / total if total else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
