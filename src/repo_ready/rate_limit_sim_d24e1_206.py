"""Deterministic token-bucket and sliding-window-counter rate-limit simulators.

Both limiters are driven entirely by explicit float timestamps (seconds) passed
by the caller; nothing reads the wall clock, so a trace always replays to the
same decisions.  ``simulate`` feeds a request trace through a limiter and
returns per-request decisions plus aggregate rejection statistics.

Timestamps must be finite and non-decreasing (equal timestamps model a burst).
Invalid parameters or traces raise ``ValueError`` before any state changes, so
a bad input never yields a partially applied simulation.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Union

# Tolerance for float comparisons so refills such as ``0.1 s * 10 tokens/s``
# are not denied because of accumulated rounding error.
_EPS = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``retry_after_s`` is 0.0 when allowed; otherwise the earliest delay after
    which the same request would be allowed if no other requests arrive.
    ``remaining`` is the capacity left after this request was processed.
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions and aggregate rejection statistics for a trace."""

    decisions: tuple[Decision, ...]
    total_requests: int
    allowed_count: int
    rejected_count: int
    rejection_rate: float
    max_retry_after_s: float


def _positive(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return float(value)


def _timestamp(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    if not math.isfinite(value):
        raise ValueError("timestamp must be finite")
    return float(value)


class _Limiter:
    def __init__(self) -> None:
        self._last_ts: float | None = None

    @property
    def last_timestamp(self) -> float | None:
        """Timestamp of the most recent request, or ``None`` if none yet."""
        return self._last_ts

    def _advance(self, timestamp: float) -> float:
        ts = _timestamp(timestamp)
        if self._last_ts is not None and ts < self._last_ts:
            raise ValueError("timestamps must be non-decreasing")
        self._last_ts = ts
        return ts


class TokenBucket(_Limiter):
    """Bucket holding up to ``capacity`` tokens, refilled at ``rate_per_s``.

    The bucket starts full, so a burst of up to ``capacity`` requests at one
    instant is absorbed before throttling begins.
    """

    def __init__(self, rate_per_s: float, capacity: float) -> None:
        super().__init__()
        self.rate_per_s = _positive("rate_per_s", rate_per_s)
        self.capacity = _positive("capacity", capacity)
        self._tokens = self.capacity

    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Try to spend ``cost`` tokens at ``timestamp``."""
        cost = _positive("cost", cost)
        if cost > self.capacity:
            raise ValueError("cost exceeds capacity and can never be allowed")
        previous = self._last_ts
        ts = self._advance(timestamp)
        if previous is not None:
            refill = (ts - previous) * self.rate_per_s
            self._tokens = min(self.capacity, self._tokens + refill)
        if self._tokens + _EPS >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(ts, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(ts, False, retry_after, self._tokens)


class SlidingWindowCounter(_Limiter):
    """Sliding-window counter allowing ``limit`` units per ``window_s``.

    Windows are fixed slots ``[k * window_s, (k + 1) * window_s)``.  The usage
    estimate is the current slot's count plus the previous slot's count
    weighted by how much of the previous slot still overlaps the sliding
    window ending at the request timestamp.
    """

    def __init__(self, limit: float, window_s: float) -> None:
        super().__init__()
        self.limit = _positive("limit", limit)
        self.window_s = _positive("window_s", window_s)
        self._window_index: int | None = None
        self._current = 0.0
        self._previous = 0.0

    def _roll(self, ts: float) -> int:
        index = math.floor(ts / self.window_s)
        if self._window_index is None or index > self._window_index + 1:
            self._previous = 0.0
            self._current = 0.0
        elif index == self._window_index + 1:
            self._previous = self._current
            self._current = 0.0
        self._window_index = index
        return index

    def acquire(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Try to consume ``cost`` units of quota at ``timestamp``."""
        cost = _positive("cost", cost)
        if cost > self.limit:
            raise ValueError("cost exceeds limit and can never be allowed")
        ts = self._advance(timestamp)
        start = self._roll(ts) * self.window_s
        elapsed = (ts - start) / self.window_s
        estimate = self._previous * (1.0 - elapsed) + self._current
        if estimate + cost <= self.limit + _EPS:
            self._current += cost
            return Decision(ts, True, 0.0, max(0.0, self.limit - estimate - cost))
        retry_after = self._retry_at(start, cost) - ts
        return Decision(ts, False, max(0.0, retry_after), max(0.0, self.limit - estimate))

    def _retry_at(self, start: float, cost: float) -> float:
        # Still within the current slot once enough of the previous slot decays.
        if self._current + cost <= self.limit + _EPS and self._previous > 0:
            needed = 1.0 - (self.limit - self._current - cost) / self._previous
            return start + needed * self.window_s
        # Otherwise wait for the next slot, where the current count decays.
        needed = 0.0
        if self._current > 0:
            needed = max(0.0, 1.0 - (self.limit - cost) / self._current)
        return start + (1.0 + needed) * self.window_s


Limiter = Union[TokenBucket, SlidingWindowCounter]


def simulate(limiter: Limiter, timestamps: Sequence[float], cost: float = 1.0) -> SimulationResult:
    """Replay ``timestamps`` through ``limiter`` and summarise the decisions.

    The whole trace is validated before the limiter is touched: a non-finite
    or decreasing timestamp (including one earlier than the limiter's last
    request) raises ``ValueError`` and leaves the limiter unchanged.
    """
    _positive("cost", cost)
    previous = limiter.last_timestamp
    for raw in timestamps:
        ts = _timestamp(raw)
        if previous is not None and ts < previous:
            raise ValueError("timestamps must be non-decreasing")
        previous = ts

    decisions = tuple(limiter.acquire(ts, cost) for ts in timestamps)
    total = len(decisions)
    allowed = sum(1 for decision in decisions if decision.allowed)
    rejected = total - allowed
    return SimulationResult(
        decisions=decisions,
        total_requests=total,
        allowed_count=allowed,
        rejected_count=rejected,
        rejection_rate=rejected / total if total else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
