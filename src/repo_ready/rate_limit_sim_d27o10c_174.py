"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven by explicit float timestamps (no
wall-clock access) and implemented with the standard library only:

* :class:`TokenBucket` refills ``rate`` tokens per second up to ``capacity``.
  A request costing ``c`` tokens is admitted when at least ``c`` tokens are
  available.
* :class:`SlidingWindowCounter` allows ``limit`` units per ``window_s``
  seconds.  It keeps two fixed windows: the count admitted in the previous
  window, weighted by the share of it that still overlaps the sliding window,
  plus the count admitted in the current window.

Every request returns a :class:`Decision` with the allow/deny verdict, the
``retry_after_s`` hint, and the remaining quota.  :func:`simulate` replays a
whole trace and aggregates :class:`RejectionStats`.

Precision
---------
Timestamps are floats, so refill arithmetic carries rounding error that grows
with the magnitude of the timestamp.  Admission therefore tolerates a small
slack equal to a few units in the last place of the timestamp, scaled by the
refill rate, plus an absolute ``1e-9`` quota slack.  ``retry_after_s`` is the
exact wait for the quota to refill, so a client that retries after exactly
that many seconds is admitted.  A denied request never gets a retry hint of
``0.0``.

Invalid input (non-positive or non-finite rates, capacities, windows or costs,
non-finite or decreasing timestamps) raises :class:`ValueError`.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from numbers import Real
from typing import Protocol, Union

__all__ = [
    "Decision",
    "RejectionStats",
    "SimulationResult",
    "SlidingWindowCounter",
    "TokenBucket",
    "TraceItem",
    "simulate",
]

_QUOTA_SLACK = 1e-9
_TIME_ULPS = 8.0

TraceItem = Union[float, tuple[float, float]]


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``retry_after_s`` is ``0.0`` for admitted requests.  ``remaining_tokens``
    is the quota left after the request (tokens for the bucket, units of the
    window limit for the sliding-window counter).
    """

    timestamp: float
    cost: float
    allowed: bool
    retry_after_s: float
    remaining_tokens: float


@dataclass(frozen=True)
class RejectionStats:
    total: int
    allowed: int
    denied: int
    rejection_rate: float


@dataclass(frozen=True)
class SimulationResult:
    decisions: tuple[Decision, ...]
    stats: RejectionStats


class Limiter(Protocol):
    def try_request(self, timestamp: float, cost: float = 1.0) -> Decision: ...


def _check_positive(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be a finite positive number, got {value!r}")
    return number


def _check_timestamp(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"timestamp must be a real number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"timestamp must be finite, got {value!r}")
    return number


def _check_real(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def _check_cost(cost: object, capacity: float) -> float:
    number = _check_positive("cost", cost)
    if number > capacity:
        raise ValueError(f"cost {number} exceeds capacity {capacity}; it can never be admitted")
    return number


def _time_slack(*timestamps: float) -> float:
    scale = max(1.0, *(abs(t) for t in timestamps))
    return _TIME_ULPS * math.ulp(scale)


def _snap(value: float, slack: float) -> float:
    """Remove float noise: clamp negatives, and snap to 0 or a whole number within ``slack``."""
    if value < 0.0 or abs(value) <= slack:
        return 0.0
    nearest = round(value)
    if abs(value - nearest) <= slack:
        return float(nearest)
    return value


class TokenBucket:
    """Token bucket refilled at ``rate`` tokens per second, holding at most ``capacity``.

    The bucket starts at ``initial_tokens`` (default: full) at ``start_time``.
    Burst absorption: up to ``capacity`` tokens can be spent back to back.
    """

    def __init__(
        self,
        rate: float,
        capacity: float,
        *,
        initial_tokens: float | None = None,
        start_time: float = 0.0,
    ) -> None:
        self.rate = _check_positive("rate", rate)
        self.capacity = _check_positive("capacity", capacity)
        start = _check_timestamp(start_time)
        if initial_tokens is None:
            initial = self.capacity
        else:
            initial = float(_check_real("initial_tokens", initial_tokens))
            if not 0.0 <= initial <= self.capacity:
                raise ValueError(
                    f"initial_tokens must be within [0, capacity={self.capacity}], got {initial_tokens!r}"
                )
        self._tokens = initial
        self._last = start

    @property
    def last_timestamp(self) -> float:
        return self._last

    def tokens_at(self, timestamp: float) -> float:
        """Tokens available at ``timestamp`` without consuming any."""
        t = _check_timestamp(timestamp)
        if t < self._last:
            raise ValueError(f"timestamp {t} is before last timestamp {self._last}")
        refilled = min(self.capacity, self._tokens + (t - self._last) * self.rate)
        return _snap(refilled, _QUOTA_SLACK)

    def try_request(self, timestamp: float, cost: float = 1.0) -> Decision:
        t = _check_timestamp(timestamp)
        if t < self._last:
            raise ValueError(f"timestamp {t} is before last timestamp {self._last}")
        units = _check_cost(cost, self.capacity)

        slack = _time_slack(self._last, t) * self.rate + _QUOTA_SLACK
        tokens = min(self.capacity, self._tokens + (t - self._last) * self.rate)
        self._last = t

        if tokens + slack >= units:
            tokens = _snap(tokens - units, slack)
            self._tokens = tokens
            return Decision(t, units, True, 0.0, tokens)

        self._tokens = _snap(tokens, slack)
        retry = (units - tokens) / self.rate
        return Decision(t, units, False, retry, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter allowing ``limit`` units per ``window_s`` seconds.

    Two fixed windows are kept.  The estimated usage at time ``t`` is the
    previous window's count times the fraction of it still inside the sliding
    window, plus the current window's count.
    """

    def __init__(self, limit: float, window_s: float, *, start_time: float = 0.0) -> None:
        self.limit = _check_positive("limit", limit)
        self.window_s = _check_positive("window_s", window_s)
        start = _check_timestamp(start_time)
        self._index = math.floor(start / self.window_s)
        self._current = 0.0
        self._previous = 0.0
        self._last = start

    @property
    def last_timestamp(self) -> float:
        return self._last

    def _advance(self, t: float) -> None:
        index = math.floor(t / self.window_s)
        if index > self._index:
            self._previous = self._current if index == self._index + 1 else 0.0
            self._current = 0.0
            self._index = index

    def _fraction(self, t: float) -> float:
        start = self._index * self.window_s
        return min(1.0, max(0.0, (t - start) / self.window_s))

    def _estimate(self, fraction: float) -> float:
        return self._previous * (1.0 - fraction) + self._current

    def _retry_after(self, t: float, fraction: float, units: float) -> float:
        """Smallest wait after ``t`` until ``units`` would be admitted."""
        if self._current + units <= self.limit:
            # Still this window: the previous-window weight must shrink enough.
            needed = 1.0 - (self.limit - self._current - units) / self._previous
            delta = (needed - fraction) * self.window_s
        else:
            # Need the next window, where the old current count becomes previous.
            into_next = 1.0 - (self.limit - units) / self._current
            delta = (1.0 - fraction + max(0.0, into_next)) * self.window_s
        if delta <= 0.0:
            delta = math.ulp(max(1.0, abs(t)))
        return delta

    def remaining_at(self, timestamp: float) -> float:
        """Units still admissible at ``timestamp`` without consuming any."""
        t = _check_timestamp(timestamp)
        if t < self._last:
            raise ValueError(f"timestamp {t} is before last timestamp {self._last}")
        index = math.floor(t / self.window_s)
        if index > self._index:
            previous = self._current if index == self._index + 1 else 0.0
            current = 0.0
            start = index * self.window_s
        else:
            previous, current, start = self._previous, self._current, self._index * self.window_s
        fraction = min(1.0, max(0.0, (t - start) / self.window_s))
        estimate = previous * (1.0 - fraction) + current
        return _snap(self.limit - estimate, _QUOTA_SLACK)

    def try_request(self, timestamp: float, cost: float = 1.0) -> Decision:
        t = _check_timestamp(timestamp)
        if t < self._last:
            raise ValueError(f"timestamp {t} is before last timestamp {self._last}")
        units = _check_cost(cost, self.limit)

        self._last = t
        self._advance(t)
        fraction = self._fraction(t)
        estimate = self._estimate(fraction)
        slack = _time_slack(t) * (self._previous / self.window_s) + _QUOTA_SLACK

        if estimate + units <= self.limit + slack:
            self._current += units
            remaining = _snap(self.limit - self._estimate(fraction), slack)
            return Decision(t, units, True, 0.0, remaining)

        remaining = _snap(self.limit - estimate, slack)
        retry = self._retry_after(t, fraction, units)
        return Decision(t, units, False, retry, remaining)


def _normalise(item: TraceItem) -> tuple[float, float]:
    if isinstance(item, tuple):
        if len(item) != 2:
            raise ValueError(f"trace item must be a timestamp or (timestamp, cost), got {item!r}")
        return item[0], item[1]
    return item, 1.0


def simulate(limiter: Limiter, trace: Iterable[TraceItem]) -> SimulationResult:
    """Replay ``trace`` through ``limiter`` and aggregate the decisions.

    Each trace item is either a timestamp (cost 1.0) or a ``(timestamp, cost)``
    pair.  Timestamps must be finite and non-decreasing; violations raise
    :class:`ValueError` before the offending request is applied.
    """
    decisions: list[Decision] = []
    previous: float | None = None
    for item in trace:
        timestamp, cost = _normalise(item)
        checked = _check_timestamp(timestamp)
        if previous is not None and checked < previous:
            raise ValueError(f"trace timestamps must be non-decreasing: {checked} follows {previous}")
        previous = checked
        decisions.append(limiter.try_request(checked, cost))

    total = len(decisions)
    allowed = sum(1 for d in decisions if d.allowed)
    denied = total - allowed
    rate = denied / total if total else 0.0
    stats = RejectionStats(total=total, allowed=allowed, denied=denied, rejection_rate=rate)
    return SimulationResult(decisions=tuple(decisions), stats=stats)

