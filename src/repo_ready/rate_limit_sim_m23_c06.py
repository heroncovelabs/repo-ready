"""Deterministic rate-limit simulators for API quota planning.

Two classic limiters are modelled, both driven purely by caller-supplied
float timestamps (seconds) so simulations are reproducible and never consult
a wall clock:

* :class:`TokenBucket` holds up to ``capacity`` tokens and refills
  continuously at ``refill_rate_per_s``.  Bursts up to ``capacity`` are
  absorbed instantly; sustained traffic is limited to the refill rate.
* :class:`SlidingWindowCounter` approximates a rolling window by weighting
  the previous fixed window's count by how much of it still overlaps the
  rolling window.  Fixed windows are aligned to multiples of ``window_s``.

:func:`simulate_trace` replays a request trace through a limiter and returns
per-request decisions together with aggregate rejection statistics.

All invalid input (non-positive or non-finite rates, capacities, windows or
costs, and timestamps that go backwards) is rejected with ``ValueError``
before any state changes, so a bad trace never yields a partial result.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Union

# Tolerance for float comparisons so that waiting exactly ``retry_after_s``
# is always enough for the retried request to be allowed.
_EPS = 1e-9

TraceEntry = Union[float, tuple[float, float]]


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request against a limiter."""

    timestamp: float
    cost: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationStats:
    """Aggregate counts over a simulated trace."""

    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions and aggregate statistics for a trace."""

    decisions: tuple[Decision, ...]
    stats: SimulationStats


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


class _Limiter:
    """Shared timestamp and cost validation for the concrete limiters."""

    def __init__(self, max_cost: float) -> None:
        self._max_cost = max_cost
        self._last_ts: float | None = None

    def _check_request(self, timestamp: object, cost: object) -> tuple[float, float]:
        ts = _require_timestamp(timestamp)
        amount = _require_positive("cost", cost)
        if amount > self._max_cost:
            raise ValueError("cost exceeds limiter capacity and could never be allowed")
        if self._last_ts is not None and ts < self._last_ts:
            raise ValueError("timestamps must be monotonically non-decreasing")
        return ts, amount

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        raise NotImplementedError


class TokenBucket(_Limiter):
    """Token bucket that starts full and refills continuously."""

    def __init__(self, capacity: float, refill_rate_per_s: float) -> None:
        self.capacity = _require_positive("capacity", capacity)
        self.refill_rate_per_s = _require_positive("refill_rate_per_s", refill_rate_per_s)
        super().__init__(max_cost=self.capacity)
        self._tokens = self.capacity

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        ts, amount = self._check_request(timestamp, cost)
        if self._last_ts is not None:
            refill = (ts - self._last_ts) * self.refill_rate_per_s
            self._tokens = min(self.capacity, self._tokens + refill)
        self._last_ts = ts

        if self._tokens + _EPS >= amount:
            self._tokens = max(0.0, self._tokens - amount)
            return Decision(ts, amount, True, 0.0, self._tokens)
        retry_after = (amount - self._tokens) / self.refill_rate_per_s
        return Decision(ts, amount, False, retry_after, self._tokens)


class SlidingWindowCounter(_Limiter):
    """Sliding-window counter allowing ``limit`` units per ``window_s``."""

    def __init__(self, limit: float, window_s: float) -> None:
        self.limit = _require_positive("limit", limit)
        self.window_s = _require_positive("window_s", window_s)
        super().__init__(max_cost=self.limit)
        self._window_index: int | None = None
        self._current = 0.0
        self._previous = 0.0

    def _advance(self, ts: float) -> None:
        index = math.floor(ts / self.window_s)
        if self._window_index is None or index > self._window_index + 1:
            self._previous = 0.0
            self._current = 0.0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0.0
        self._window_index = index

    def _estimate(self, ts: float) -> float:
        assert self._window_index is not None
        elapsed = ts - self._window_index * self.window_s
        overlap = max(0.0, 1.0 - elapsed / self.window_s)
        return self._previous * overlap + self._current

    def _retry_after(self, ts: float, amount: float) -> float:
        assert self._window_index is not None
        window_start = self._window_index * self.window_s
        if self._current + amount <= self.limit + _EPS:
            # Allowed later in this window once the previous window's
            # weight has decayed enough (``_previous`` is > 0 here).
            fraction = 1.0 - (self.limit - self._current - amount) / self._previous
            allowed_at = window_start + fraction * self.window_s
        else:
            # Must wait for the next window, where today's count decays.
            fraction = max(0.0, 1.0 - (self.limit - amount) / self._current)
            allowed_at = window_start + (1.0 + fraction) * self.window_s
        return max(0.0, allowed_at - ts)

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        ts, amount = self._check_request(timestamp, cost)
        self._last_ts = ts
        self._advance(ts)

        estimate = self._estimate(ts)
        if estimate + amount <= self.limit + _EPS:
            self._current += amount
            remaining = max(0.0, self.limit - estimate - amount)
            return Decision(ts, amount, True, 0.0, remaining)
        remaining = max(0.0, self.limit - estimate)
        return Decision(ts, amount, False, self._retry_after(ts, amount), remaining)


def _split_entry(entry: TraceEntry) -> tuple[object, object]:
    if isinstance(entry, tuple):
        if len(entry) != 2:
            raise ValueError("trace entries must be a timestamp or (timestamp, cost)")
        return entry
    return entry, 1.0


def simulate_trace(limiter: _Limiter, trace: Iterable[TraceEntry]) -> SimulationResult:
    """Replay ``trace`` through ``limiter`` and collect its decisions.

    Each entry is either a timestamp (cost 1) or a ``(timestamp, cost)``
    pair.  The whole trace is validated, including monotonic timestamps,
    before the limiter is touched.
    """
    entries = [limiter._check_request(*_split_entry(entry)) for entry in trace]
    for (prev_ts, _), (ts, _) in zip(entries, entries[1:]):
        if ts < prev_ts:
            raise ValueError("trace timestamps must be monotonically non-decreasing")

    decisions = tuple(limiter.request(ts, cost) for ts, cost in entries)
    allowed = sum(1 for d in decisions if d.allowed)
    rejected = len(decisions) - allowed
    stats = SimulationStats(
        total=len(decisions),
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / len(decisions) if decisions else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
    return SimulationResult(decisions=decisions, stats=stats)
