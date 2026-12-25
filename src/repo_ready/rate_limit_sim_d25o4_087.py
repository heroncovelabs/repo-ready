"""Deterministic rate-limit simulators for API quotas.

Two classic limiters are modelled:

* :class:`TokenBucket` refills ``rate_per_s`` tokens per second up to
  ``capacity`` and spends ``cost`` tokens per allowed request, so bursts up to
  ``capacity`` are absorbed before the sustained rate applies.
* :class:`SlidingWindowCounter` approximates a sliding window by weighting the
  previous fixed window's count by how much of it still overlaps the sliding
  window, plus the current fixed window's count.  Fixed windows are aligned to
  multiples of ``window_s`` from timestamp ``0``.

Both limiters are driven purely by explicit float timestamps (seconds); they
never read the wall clock, so a trace always produces the same decisions.
Invalid parameters, non-finite values and timestamps that go backwards raise
``ValueError`` before any limiter state changes (fail-closed).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

# Tolerance for float rounding so that waiting exactly ``retry_after_s``
# is always enough for the denied request to be allowed.
_EPSILON = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``remaining`` is the quota left after the decision (tokens for the bucket,
    estimated free slots for the window).  ``retry_after_s`` is ``0.0`` for
    allowed requests, otherwise the minimum wait before the same request would
    be allowed if no other requests arrive.
    """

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
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


def _require_positive(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return value


def _require_timestamp(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a number")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("timestamp must be finite")
    return value


class _Limiter:
    """Shared timestamp and cost validation."""

    _limit: float

    def __init__(self) -> None:
        self._last_ts: float | None = None

    def _check_request(self, now: float, cost: float) -> tuple[float, float]:
        now = _require_timestamp(now)
        cost = _require_positive("cost", cost)
        if self._last_ts is not None and now < self._last_ts:
            raise ValueError("timestamps must be non-decreasing")
        if cost > self._limit:
            raise ValueError("cost exceeds limiter capacity and could never be allowed")
        return now, cost

    def request(self, now: float, cost: float = 1.0) -> Decision:
        raise NotImplementedError


class TokenBucket(_Limiter):
    """Token bucket holding at most ``capacity`` tokens, refilled continuously."""

    def __init__(
        self, rate_per_s: float, capacity: float, initial_tokens: float | None = None
    ) -> None:
        super().__init__()
        self.rate_per_s = _require_positive("rate_per_s", rate_per_s)
        self.capacity = _require_positive("capacity", capacity)
        self._limit = self.capacity
        if initial_tokens is None:
            tokens = self.capacity
        else:
            if isinstance(initial_tokens, bool) or not isinstance(initial_tokens, (int, float)):
                raise ValueError("initial_tokens must be a number")
            tokens = float(initial_tokens)
            if not math.isfinite(tokens) or not 0 <= tokens <= self.capacity:
                raise ValueError("initial_tokens must be between 0 and capacity")
        self._tokens = tokens

    def request(self, now: float, cost: float = 1.0) -> Decision:
        now, cost = self._check_request(now, cost)
        if self._last_ts is not None:
            refill = (now - self._last_ts) * self.rate_per_s
            self._tokens = min(self.capacity, self._tokens + refill)
        self._last_ts = now
        if self._tokens + _EPSILON >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate_per_s
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter(_Limiter):
    """Sliding-window counter allowing ``limit`` units per ``window_s`` seconds."""

    def __init__(self, limit: float, window_s: float) -> None:
        super().__init__()
        self.limit = _require_positive("limit", limit)
        self.window_s = _require_positive("window_s", window_s)
        self._limit = self.limit
        self._window_index: int | None = None
        self._current = 0.0
        self._previous = 0.0

    def _advance(self, now: float) -> float:
        """Roll the fixed windows forward to ``now``; return the window start."""
        index = math.floor(now / self.window_s)
        if self._window_index is None:
            self._window_index = index
        elif index == self._window_index + 1:
            self._previous, self._current = self._current, 0.0
        elif index > self._window_index + 1:
            self._previous, self._current = 0.0, 0.0
        self._window_index = index
        return index * self.window_s

    def _estimate(self, fraction: float) -> float:
        return self._previous * (1.0 - fraction) + self._current

    def request(self, now: float, cost: float = 1.0) -> Decision:
        now, cost = self._check_request(now, cost)
        window_start = self._advance(now)
        self._last_ts = now
        fraction = (now - window_start) / self.window_s
        estimate = self._estimate(fraction)
        if estimate + cost <= self.limit + _EPSILON:
            self._current += cost
            return Decision(now, True, 0.0, max(0.0, self.limit - estimate - cost))
        retry_after = self._retry_after(now, window_start, fraction, cost)
        return Decision(now, False, retry_after, max(0.0, self.limit - estimate))

    def _retry_after(self, now: float, window_start: float, fraction: float, cost: float) -> float:
        # Still within this window, the previous window's weight decays linearly.
        headroom = self.limit - self._current - cost
        if headroom >= 0 and self._previous > 0:
            needed = 1.0 - headroom / self._previous
            return max(0.0, needed - fraction) * self.window_s
        # Otherwise wait for the next window, where the current count decays.
        until_next = window_start + self.window_s - now
        if self._current <= 0:
            return until_next
        needed = max(0.0, 1.0 - (self.limit - cost) / self._current)
        return until_next + needed * self.window_s


def bursty_trace(
    burst_size: int,
    burst_count: int,
    burst_interval_s: float,
    intra_gap_s: float = 0.0,
    start_s: float = 0.0,
) -> list[float]:
    """Return timestamps for ``burst_count`` bursts of ``burst_size`` requests.

    Bursts start every ``burst_interval_s`` seconds from ``start_s``; requests
    within a burst are spaced ``intra_gap_s`` apart.
    """
    if isinstance(burst_size, bool) or not isinstance(burst_size, int) or burst_size <= 0:
        raise ValueError("burst_size must be a positive integer")
    if isinstance(burst_count, bool) or not isinstance(burst_count, int) or burst_count <= 0:
        raise ValueError("burst_count must be a positive integer")
    interval = _require_positive("burst_interval_s", burst_interval_s)
    start = _require_timestamp(start_s)
    gap = _require_timestamp(intra_gap_s)
    if gap < 0:
        raise ValueError("intra_gap_s must be non-negative")
    if gap * (burst_size - 1) > interval:
        raise ValueError("bursts would overlap; increase burst_interval_s")
    return [
        start + burst * interval + i * gap
        for burst in range(burst_count)
        for i in range(burst_size)
    ]


def _validate_trace(trace: Iterable[float]) -> list[float]:
    timestamps = [_require_timestamp(ts) for ts in trace]
    for earlier, later in zip(timestamps, timestamps[1:]):
        if later < earlier:
            raise ValueError("trace timestamps must be non-decreasing")
    return timestamps


def simulate(limiter: _Limiter, trace: Sequence[float], cost: float = 1.0) -> SimulationResult:
    """Run ``trace`` through ``limiter`` and return decisions and statistics.

    The whole trace is validated before the limiter is touched, so an invalid
    trace leaves the limiter unchanged.
    """
    timestamps = _validate_trace(trace)
    if timestamps and limiter._last_ts is not None and timestamps[0] < limiter._last_ts:
        raise ValueError("trace starts before the limiter's last timestamp")
    _require_positive("cost", cost)
    decisions = tuple(limiter.request(ts, cost) for ts in timestamps)
    allowed = sum(1 for d in decisions if d.allowed)
    total = len(decisions)
    rejected = total - allowed
    return SimulationResult(
        decisions=decisions,
        total=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejected / total if total else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
