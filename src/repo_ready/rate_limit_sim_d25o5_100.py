"""Deterministic rate-limit simulators for API quotas.

Pure standard library.  Two limiters are provided, both driven by explicit
float timestamps (no wall-clock reads), so every decision is reproducible:

- :class:`TokenBucket`: holds up to ``capacity`` tokens, starts full and
  refills continuously at ``rate`` tokens per second.  A request costing
  ``cost`` tokens is allowed when that many tokens are available, which lets
  a full bucket absorb a burst of up to ``capacity`` requests at once.
- :class:`SlidingWindowCounter`: allows at most ``limit`` requests per
  ``window_s`` seconds.  It keeps counts for the current and previous fixed
  windows and estimates the sliding count as
  ``previous * (1 - elapsed_fraction) + current``.

Each ``request(now)`` returns a :class:`LimitDecision` with ``allowed``,
``retry_after_s`` (0.0 when allowed, otherwise the earliest delay after which
the same request would be allowed, assuming no other requests) and
``remaining`` (whole or fractional quota left after the decision).

:func:`simulate` replays a trace of non-decreasing timestamps through a
limiter and returns a :class:`SimulationReport` with per-request decisions
and aggregate rejection statistics.

Invalid parameters, non-finite or non-numeric values, and timestamps that go
backwards raise :class:`ValueError`.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field

__all__ = [
    "LimitDecision",
    "SimulationReport",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate",
]

_EPSILON = 1e-9


@dataclass(frozen=True)
class LimitDecision:
    """Outcome of one request against a limiter."""

    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationReport:
    """Per-request decisions of a trace plus aggregate rejection stats."""

    decisions: tuple[LimitDecision, ...]
    timestamps: tuple[float, ...]
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float = 0.0
    rejected_timestamps: tuple[float, ...] = field(default=())


def _check_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def _positive(value: object, name: str) -> float:
    number = _check_number(value, name)
    if number <= 0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return number


def _timestamp(value: object, last: float | None) -> float:
    now = _check_number(value, "timestamp")
    if last is not None and now < last:
        raise ValueError(f"timestamps must be non-decreasing: {now!r} < {last!r}")
    return now


class TokenBucket:
    """Token bucket with continuous refill driven by explicit timestamps."""

    def __init__(self, rate: float, capacity: float) -> None:
        """Create a bucket refilling ``rate`` tokens/s up to ``capacity``.

        Both must be positive and finite; the bucket starts full.
        Raises :class:`ValueError` otherwise.
        """
        self.rate = _positive(rate, "rate")
        self.capacity = _positive(capacity, "capacity")
        self._tokens = self.capacity
        self._last: float | None = None

    def request(self, now: float, cost: float = 1.0) -> LimitDecision:
        """Try to take ``cost`` tokens at time ``now``.

        ``cost`` must be positive and at most ``capacity``; ``now`` must not
        be earlier than the previous request.  Raises :class:`ValueError`
        otherwise.
        """
        cost = _positive(cost, "cost")
        if cost > self.capacity:
            raise ValueError(f"cost {cost!r} exceeds capacity {self.capacity!r}")
        now = _timestamp(now, self._last)
        if self._last is not None:
            elapsed = now - self._last
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate)
        self._last = now
        if self._tokens + _EPSILON >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return LimitDecision(True, 0.0, self._tokens)
        retry_after = (cost - self._tokens) / self.rate
        return LimitDecision(False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter allowing ``limit`` requests per ``window_s``.

    Counts are kept for fixed windows; the sliding estimate weights the
    previous window by the part of it that still overlaps the sliding window.
    """

    def __init__(self, limit: int, window_s: float) -> None:
        """Create a counter allowing ``limit`` (positive int) per ``window_s``.

        Raises :class:`ValueError` when ``limit`` is not a positive integer or
        ``window_s`` is not a positive finite number.
        """
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError(f"limit must be a positive integer, got {limit!r}")
        self.limit = limit
        self.window_s = _positive(window_s, "window_s")
        self._index: int | None = None
        self._current = 0
        self._previous = 0
        self._last: float | None = None

    def _retry_after(self, now: float, index: int) -> float:
        """Earliest delay after which one more request fits, assuming no traffic."""
        for k in (index, index + 1, index + 2):
            if self._index is None:
                return 0.0
            if k == self._index:
                prev, cur = float(self._previous), float(self._current)
            elif k == self._index + 1:
                prev, cur = float(self._current), 0.0
            else:
                prev, cur = 0.0, 0.0
            slack = self.limit - 1 - cur
            if slack < 0:
                continue
            if prev <= slack:
                fraction = 0.0
            else:
                fraction = 1.0 - slack / prev
            if fraction >= 1.0:
                continue
            start = k * self.window_s
            target = max(now, start + fraction * self.window_s)
            return target - now
        return 0.0

    def request(self, now: float) -> LimitDecision:
        """Count a request at time ``now`` and return its decision.

        ``now`` must not be earlier than the previous request.  Raises
        :class:`ValueError` otherwise.
        """
        now = _timestamp(now, self._last)
        self._last = now
        index = math.floor(now / self.window_s)
        if self._index is None or index > self._index + 1:
            self._previous = 0
        elif index == self._index + 1:
            self._previous = self._current
        if self._index is None or index != self._index:
            self._current = 0
            self._index = index
        fraction = now / self.window_s - index
        fraction = min(max(fraction, 0.0), 1.0)
        estimate = self._previous * (1.0 - fraction) + self._current
        if estimate + 1.0 <= self.limit + _EPSILON:
            self._current += 1
            estimate += 1.0
            return LimitDecision(True, 0.0, max(0.0, self.limit - estimate))
        retry_after = self._retry_after(now, index)
        return LimitDecision(False, retry_after, max(0.0, self.limit - estimate))


def simulate(limiter: TokenBucket | SlidingWindowCounter, timestamps: Iterable[float]) -> SimulationReport:
    """Replay ``timestamps`` (non-decreasing) through ``limiter``.

    Each timestamp is one unit-cost request.  Returns the decisions in trace
    order and aggregate stats: allowed and rejected counts, the rejection rate
    (0.0 for an empty trace), the largest ``retry_after_s`` among rejections
    and the timestamps of the rejected requests.  Raises :class:`ValueError`
    for malformed or out-of-order timestamps.
    """
    times: list[float] = []
    decisions: list[LimitDecision] = []
    last: float | None = None
    for raw in timestamps:
        now = _timestamp(raw, last)
        last = now
        times.append(now)
        decisions.append(limiter.request(now))
    rejected_at = tuple(t for t, d in zip(times, decisions) if not d.allowed)
    rejected = len(rejected_at)
    total = len(decisions)
    return SimulationReport(
        decisions=tuple(decisions),
        timestamps=tuple(times),
        allowed=total - rejected,
        rejected=rejected,
        rejection_rate=rejected / total if total else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions if not d.allowed), default=0.0),
        rejected_timestamps=rejected_at,
    )
