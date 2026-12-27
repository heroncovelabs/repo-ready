"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven purely by explicit float timestamps in
seconds (no wall-clock access, stdlib only):

* ``TokenBucket(rate, capacity, start=0.0)`` - starts full, refills at ``rate``
  tokens per second up to ``capacity`` and spends one token per admitted
  request, so bursts up to ``capacity`` are absorbed.
* ``SlidingWindowCounter(limit, window_s, start=0.0)`` - keeps counts for two
  fixed windows.  The estimate is ``previous * overlap + current`` where
  ``overlap`` is the share of the previous window that still lies inside the
  sliding window ending at the request time.

Each ``try_acquire(now)`` returns a ``Decision`` with the allow/deny outcome,
``retry_after_s`` (``0.0`` when allowed, strictly positive when denied) and the
``remaining`` quota after the decision.  ``simulate`` runs a whole trace of
non-decreasing timestamps and aggregates ``RejectionStats``.

Float rounding is absorbed by a tolerance scaled to the magnitude of the
timestamp (a few ulps of ``now`` converted to quota units, plus ``1e-9`` quota
units).  A request retried exactly ``retry_after_s`` later is therefore admitted,
and ten refills of ``0.1`` seconds at rate ``1.0`` yield one whole token.
Invalid parameters and traces raise ``ValueError``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence, Tuple, Union

__all__ = [
    "Decision",
    "RejectionStats",
    "SimulationReport",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate",
]

_QUOTA_EPS = 1e-9
_ULP_SPAN = 4.0

Number = Union[int, float]


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request at ``timestamp``."""

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class RejectionStats:
    """Aggregate counts over a simulated trace."""

    total: int
    allowed: int
    denied: int
    rejection_rate: float


@dataclass(frozen=True)
class SimulationReport:
    """Per-request decisions plus aggregate statistics for a trace."""

    decisions: Tuple[Decision, ...]
    stats: RejectionStats


def _check_number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _check_positive(name: str, value: object) -> float:
    result = _check_number(name, value)
    if result <= 0.0:
        raise ValueError(f"{name} must be positive")
    return result


def _check_timestamp(name: str, value: object, minimum: Optional[float]) -> float:
    result = _check_number(name, value)
    if minimum is not None and result < minimum:
        raise ValueError(f"{name} must not be earlier than the previous timestamp")
    return result


def _time_tolerance(now: float) -> float:
    """Tolerance in seconds covering float rounding of ``now`` (a few ulps)."""
    return _ULP_SPAN * math.ulp(max(1.0, abs(now)))


def _min_retry(now: float) -> float:
    """Smallest positive wait reported for a denied request."""
    return math.ulp(max(1.0, abs(now)))


class TokenBucket:
    """Token bucket with explicit timestamps; starts full at ``start``."""

    def __init__(self, rate: Number, capacity: Number, start: Number = 0.0) -> None:
        self._rate = _check_positive("rate", rate)
        self._capacity = _check_positive("capacity", capacity)
        self._last = _check_timestamp("start", start, None)
        self._tokens = self._capacity

    @property
    def rate(self) -> float:
        return self._rate

    @property
    def capacity(self) -> float:
        return self._capacity

    def try_acquire(self, now: Number) -> Decision:
        """Admit or deny one request arriving at ``now``."""
        now = _check_timestamp("now", now, self._last)
        elapsed = now - self._last
        if elapsed > 0.0:
            self._tokens = min(
                self._capacity, self._tokens + elapsed * self._rate
            )
        self._last = now

        tolerance = _QUOTA_EPS + self._rate * _time_tolerance(now)
        if self._tokens + tolerance >= 1.0:
            self._tokens = max(0.0, self._tokens - 1.0)
            return Decision(now, True, 0.0, self._tokens)

        deficit = 1.0 - self._tokens
        retry = max(deficit / self._rate, _min_retry(now))
        return Decision(now, False, retry, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter over two fixed windows of ``window_s`` seconds."""

    def __init__(self, limit: Number, window_s: Number, start: Number = 0.0) -> None:
        self._limit = _check_positive("limit", limit)
        self._window = _check_positive("window_s", window_s)
        self._last = _check_timestamp("start", start, None)
        self._index = math.floor(self._last / self._window)
        self._current = 0
        self._previous = 0

    @property
    def limit(self) -> float:
        return self._limit

    @property
    def window_s(self) -> float:
        return self._window

    def _advance(self, index: int) -> None:
        if index == self._index:
            return
        self._previous = self._current if index == self._index + 1 else 0
        self._current = 0
        self._index = index

    def _estimate(self, now: float) -> Tuple[float, float]:
        """Return (estimate, overlap-share of previous window) at ``now``."""
        start = self._index * self._window
        fraction = min(max((now - start) / self._window, 0.0), 1.0)
        overlap = 1.0 - fraction
        return self._previous * overlap + self._current, overlap

    def _retry_after(self, now: float) -> float:
        """Seconds from ``now`` until a request would be admitted (no state change)."""
        # Window k (relative to the current one) has previous count p_k and
        # current count c_k at its start; the estimate only falls over time
        # while the previous count weighs in, so search the earliest instant.
        for offset in range(3):
            index = self._index + offset
            if offset == 0:
                prev_count, cur_count = self._previous, self._current
            elif offset == 1:
                prev_count, cur_count = self._current, 0
            else:
                prev_count, cur_count = 0, 0
            start = index * self._window
            end = start + self._window
            headroom = self._limit - 1.0 - cur_count
            if headroom < 0.0:
                continue
            tolerance = _QUOTA_EPS + prev_count * _time_tolerance(now) / self._window
            if prev_count <= headroom + tolerance:
                candidate = max(now, start)
            else:
                allowed_share = (headroom + tolerance) / prev_count
                candidate = max(now, start + self._window * (1.0 - allowed_share))
            if candidate < end:
                return max(candidate - now, _min_retry(now))
        return self._window  # pragma: no cover - unreachable for limit >= 1

    def try_acquire(self, now: Number) -> Decision:
        """Admit or deny one request arriving at ``now``."""
        now = _check_timestamp("now", now, self._last)
        self._last = now
        self._advance(math.floor(now / self._window))

        estimate, overlap = self._estimate(now)
        tolerance = _QUOTA_EPS + self._previous * _time_tolerance(now) / self._window
        if estimate + 1.0 <= self._limit + tolerance:
            self._current += 1
            estimate, _ = self._estimate(now)
            return Decision(now, True, 0.0, max(0.0, self._limit - estimate))

        retry = self._retry_after(now)
        return Decision(now, False, retry, max(0.0, self._limit - estimate))


def _validate_trace(trace: Iterable[Number], last: float) -> Sequence[float]:
    timestamps = []
    previous: Optional[float] = last
    for raw in trace:
        value = _check_timestamp("timestamp", raw, previous)
        timestamps.append(value)
        previous = value
    return timestamps


def simulate(limiter: Union[TokenBucket, SlidingWindowCounter],
             trace: Iterable[Number]) -> SimulationReport:
    """Run ``trace`` (non-decreasing timestamps) through ``limiter``.

    The whole trace is validated before any request is applied, so an invalid
    trace leaves the limiter untouched and raises ``ValueError``.
    """
    timestamps = _validate_trace(trace, limiter._last)
    decisions = tuple(limiter.try_acquire(t) for t in timestamps)
    total = len(decisions)
    allowed = sum(1 for d in decisions if d.allowed)
    denied = total - allowed
    rate = denied / total if total else 0.0
    return SimulationReport(
        decisions=decisions,
        stats=RejectionStats(
            total=total, allowed=allowed, denied=denied, rejection_rate=rate
        ),
    )
