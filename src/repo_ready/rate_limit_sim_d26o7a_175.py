"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven purely by explicit float timestamps
(seconds) supplied by the caller; no wall-clock is ever read:

* :class:`TokenBucket` holds up to ``capacity`` tokens and refills continuously
  at ``rate_per_s`` tokens per second.  A request consumes ``cost`` tokens.
* :class:`SlidingWindowCounter` approximates a sliding window of ``window_s``
  seconds allowing ``limit`` units by weighting the previous fixed window's
  count by the fraction of it still overlapping the sliding window.  Fixed
  windows are aligned to multiples of ``window_s`` starting at ``0.0``.

:func:`simulate` replays a trace of request timestamps through a limiter and
returns per-request decisions plus aggregate rejection statistics.

Invalid parameters and non-monotonic timestamps fail closed with
:class:`ValueError`; a rejected call never mutates limiter state.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

# Tolerance absorbing float rounding in refill/weight arithmetic so that, for
# example, exactly one refill interval later a full token is available.
EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request.

    ``retry_after_s`` is ``0.0`` when allowed, otherwise the minimum delay after
    which the same request would be allowed (assuming no other traffic).
    ``remaining`` is the capacity left after this decision.
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions and aggregate statistics from :func:`simulate`."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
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


class _Limiter:
    """Shared timestamp bookkeeping for the concrete limiters."""

    def __init__(self, cost: float, max_cost: float) -> None:
        self.cost = _require_positive("cost", cost)
        if self.cost > max_cost:
            raise ValueError("cost must not exceed the limiter capacity")
        self._last_ts: float | None = None

    @property
    def last_timestamp(self) -> float | None:
        return self._last_ts

    def _check_timestamp(self, timestamp: float) -> float:
        ts = _require_timestamp(timestamp)
        if self._last_ts is not None and ts < self._last_ts:
            raise ValueError("timestamps must be monotonically non-decreasing")
        return ts

    def request(self, timestamp: float) -> Decision:
        raise NotImplementedError


class TokenBucket(_Limiter):
    """Token bucket starting full with ``capacity`` tokens."""

    def __init__(self, rate_per_s: float, capacity: float, cost: float = 1.0) -> None:
        self.rate_per_s = _require_positive("rate_per_s", rate_per_s)
        self.capacity = _require_positive("capacity", capacity)
        super().__init__(cost, self.capacity)
        self._tokens = self.capacity

    def request(self, timestamp: float) -> Decision:
        ts = self._check_timestamp(timestamp)
        if self._last_ts is not None:
            refill = (ts - self._last_ts) * self.rate_per_s
            self._tokens = min(self.capacity, self._tokens + refill)
        self._last_ts = ts

        if self._tokens + EPSILON >= self.cost:
            self._tokens = max(0.0, self._tokens - self.cost)
            return Decision(ts, True, 0.0, self._tokens)
        retry_after = (self.cost - self._tokens) / self.rate_per_s
        return Decision(ts, False, retry_after, self._tokens)


class SlidingWindowCounter(_Limiter):
    """Sliding-window counter allowing ``limit`` units per ``window_s``."""

    def __init__(self, limit: float, window_s: float, cost: float = 1.0) -> None:
        self.limit = _require_positive("limit", limit)
        self.window_s = _require_positive("window_s", window_s)
        super().__init__(cost, self.limit)
        self._window_index: int | None = None
        self._previous = 0.0
        self._current = 0.0

    def _advance(self, ts: float) -> None:
        index = math.floor(ts / self.window_s)
        if self._window_index is None or index > self._window_index + 1:
            self._previous = 0.0
            self._current = 0.0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0.0
        self._window_index = index

    def request(self, timestamp: float) -> Decision:
        ts = self._check_timestamp(timestamp)
        self._advance(ts)
        self._last_ts = ts

        window_start = self._window_index * self.window_s
        elapsed = ts - window_start
        weight = 1.0 - elapsed / self.window_s
        estimate = self._previous * weight + self._current

        if estimate + self.cost <= self.limit + EPSILON:
            self._current += self.cost
            remaining = max(0.0, self.limit - (estimate + self.cost))
            return Decision(ts, True, 0.0, remaining)

        remaining = max(0.0, self.limit - estimate)
        room = self.limit - self._current - self.cost
        if room >= -EPSILON:
            # Allowed later in this window once the previous window decays.
            wait_elapsed = self.window_s * (1.0 - max(room, 0.0) / self._previous)
            retry_after = wait_elapsed - elapsed
        else:
            # Must wait for the next window, where the current count decays.
            next_room = self.limit - self.cost
            if self._current <= next_room:
                wait_elapsed = 0.0
            else:
                wait_elapsed = self.window_s * (1.0 - next_room / self._current)
            retry_after = window_start + self.window_s + wait_elapsed - ts
        return Decision(ts, False, max(retry_after, 0.0), remaining)


def simulate(limiter: TokenBucket | SlidingWindowCounter, trace: Sequence[float]) -> SimulationResult:
    """Replay ``trace`` timestamps through ``limiter``.

    The whole trace is validated before any request is applied, so an invalid
    trace raises :class:`ValueError` without mutating the limiter.
    """
    if isinstance(trace, (str, bytes)) or not isinstance(trace, Sequence):
        raise ValueError("trace must be a sequence of timestamps")
    previous = limiter.last_timestamp
    for value in trace:
        ts = _require_timestamp(value)
        if previous is not None and ts < previous:
            raise ValueError("trace timestamps must be monotonically non-decreasing")
        previous = ts

    decisions = tuple(limiter.request(ts) for ts in trace)
    total = len(decisions)
    allowed = sum(1 for decision in decisions if decision.allowed)
    rejected = total - allowed
    return SimulationResult(
        decisions=decisions,
        total=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / total if total else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
