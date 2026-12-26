"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven by explicit float timestamps (no
wall-clock access) and implemented with the standard library only:

* :class:`TokenBucket` - ``capacity`` tokens, refilled at ``rate`` tokens per
  second. Each admitted request consumes one token, so a burst of up to
  ``capacity`` requests is absorbed at once.
* :class:`SlidingWindowCounter` - at most ``limit`` requests per ``window_s``
  seconds, estimated from two fixed windows: the admitted count of the
  previous window times the share of it that still overlaps the sliding
  window, plus the admitted count of the current window.

Precision
---------
Timestamps and parameters are float values, but their decimal meaning is what
callers reason about (``0.1`` added ten times is ``1.0``). All limiter
arithmetic therefore runs on :class:`fractions.Fraction` values built from the
shortest decimal repr of each float, so refills of ``0.1`` add up exactly.
Admission tolerates the rounding of ``t + retry_after_s`` in float arithmetic:
a tolerance of four units in the last place of the timestamp is allowed, and
``retry_after_s`` is nudged upward until the very check that admits a request
accepts ``timestamp + retry_after_s``. A denied request therefore always gets a
strictly positive ``retry_after_s`` that is sufficient when waited out.

Validation
----------
Non-finite, non-numeric (including ``bool``) or non-positive rates, capacities
and windows raise :class:`ValueError`, as do timestamps that are non-finite or
that go backwards. Nothing is silently clamped.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction

__all__ = [
    "Decision",
    "RejectionStats",
    "SimulationResult",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate_trace",
]

# Number of float ulps of the timestamp magnitude tolerated during admission.
_SLACK_ULPS = 4
# Upper bound on the upward nudging of retry_after_s to absorb float rounding.
_MAX_NUDGES = 256


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``remaining`` is the admission budget left after this request (tokens for
    the bucket, requests still admissible for the window), never negative.
    ``retry_after_s`` is ``0.0`` for admitted requests and strictly positive
    for denied ones.
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class RejectionStats:
    """Aggregate statistics over a simulated trace."""

    total: int
    allowed: int
    denied: int
    rejection_rate: float
    max_consecutive_denied: int


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions plus aggregate rejection statistics."""

    decisions: tuple[Decision, ...]
    stats: RejectionStats


def _positive_finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")
    return result


def _timestamp(value: object, previous: float | None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"timestamp must be a real number, got {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"timestamp must be finite, got {value!r}")
    if previous is not None and result < previous:
        raise ValueError(
            f"timestamps must be monotonic: {result!r} < previous {previous!r}"
        )
    return result


def _exact(value: float) -> Fraction:
    """Exact rational value of the shortest decimal repr of a float."""
    return Fraction(repr(float(value)))


def _slack(timestamp: float) -> Fraction:
    """Admission tolerance (in seconds) for a timestamp of this magnitude."""
    return _SLACK_ULPS * _exact(math.ulp(max(abs(timestamp), 1.0)))


def _nudge_retry(retry: float, timestamp: float, admits) -> float:
    """Raise ``retry`` in steps of one timestamp ulp until ``admits`` accepts it.

    The caller computes ``timestamp + retry`` in float arithmetic, so the step
    must be sized to the timestamp's resolution, not to ``retry`` itself.
    """
    for _ in range(_MAX_NUDGES):
        if admits(timestamp + retry):
            break
        retry += math.ulp(timestamp + retry)
    return retry


class TokenBucket:
    """Token bucket with explicit timestamps.

    The bucket starts full at ``start`` unless ``initial_tokens`` is given.
    """

    def __init__(
        self,
        rate: float,
        capacity: float,
        *,
        start: float = 0.0,
        initial_tokens: float | None = None,
    ) -> None:
        self._rate_f = _positive_finite(rate, "rate")
        self._capacity_f = _positive_finite(capacity, "capacity")
        self._rate = _exact(self._rate_f)
        self._capacity = _exact(self._capacity_f)
        self._start = _timestamp(start, None)
        if initial_tokens is None:
            tokens = self._capacity
        else:
            if isinstance(initial_tokens, bool) or not isinstance(
                initial_tokens, (int, float)
            ):
                raise ValueError(
                    f"initial_tokens must be a real number, got {initial_tokens!r}"
                )
            if not math.isfinite(float(initial_tokens)):
                raise ValueError("initial_tokens must be finite")
            tokens = _exact(float(initial_tokens))
            if tokens < 0 or tokens > self._capacity:
                raise ValueError("initial_tokens must be within [0, capacity]")
        self._tokens = tokens
        self._last_ts: float = self._start
        self._last = _exact(self._start)

    @property
    def rate(self) -> float:
        return self._rate_f

    @property
    def capacity(self) -> float:
        return self._capacity_f

    def _projected(self, timestamp: float) -> Fraction:
        elapsed = _exact(timestamp) - self._last
        return min(self._capacity, self._tokens + self._rate * elapsed)

    def _admits(self, timestamp: float) -> bool:
        projected = self._projected(timestamp)
        return projected + self._rate * _slack(timestamp) >= 1

    def allow(self, timestamp: float) -> Decision:
        """Process one request at ``timestamp`` and return its decision."""
        ts = _timestamp(timestamp, self._last_ts)
        projected = self._projected(ts)
        if projected + self._rate * _slack(ts) >= 1:
            self._tokens = max(projected - 1, Fraction(0))
            self._update(ts)
            return Decision(ts, True, 0.0, float(self._tokens))

        self._tokens = projected
        self._update(ts)
        deficit = 1 - projected
        retry = float(deficit / self._rate - _slack(ts))
        retry = max(retry, math.nextafter(0.0, math.inf))
        retry = _nudge_retry(retry, ts, self._admits)
        return Decision(ts, False, retry, float(max(projected, Fraction(0))))

    def _update(self, ts: float) -> None:
        self._last = _exact(ts)
        self._last_ts = ts


class SlidingWindowCounter:
    """Sliding-window counter over two fixed windows of ``window_s`` seconds.

    The estimate at time ``t`` is ``prev * (1 - f) + cur`` where ``prev`` and
    ``cur`` are the admitted counts of the previous and current fixed windows
    and ``f`` is the elapsed fraction of the current window. A request is
    admitted while the estimate plus one stays within ``limit``.
    """

    def __init__(self, limit: float, window_s: float, *, start: float = 0.0) -> None:
        self._limit_f = _positive_finite(limit, "limit")
        self._window_f = _positive_finite(window_s, "window_s")
        self._limit = _exact(self._limit_f)
        self._window = _exact(self._window_f)
        self._start = _timestamp(start, None)
        self._index = self._window_index(_exact(self._start))
        self._prev = Fraction(0)
        self._cur = Fraction(0)
        self._last_ts: float = self._start

    @property
    def limit(self) -> float:
        return self._limit_f

    @property
    def window_s(self) -> float:
        return self._window_f

    def _window_index(self, t: Fraction) -> int:
        return math.floor(t / self._window)

    def _rolled(self, index: int) -> tuple[Fraction, Fraction]:
        """(prev, cur) counts as seen from window ``index``."""
        if index == self._index:
            return self._prev, self._cur
        if index == self._index + 1:
            return self._cur, Fraction(0)
        return Fraction(0), Fraction(0)

    def _estimate(self, timestamp: float) -> Fraction:
        t = _exact(timestamp)
        index = self._window_index(t)
        prev, cur = self._rolled(index)
        start = index * self._window
        fraction = (t - start) / self._window
        return prev * (1 - fraction) + cur

    def _admits(self, timestamp: float) -> bool:
        tolerance = self._limit / self._window * _slack(timestamp)
        return self._estimate(timestamp) + 1 <= self._limit + tolerance

    def _earliest_admit(self, timestamp: float) -> Fraction:
        """Earliest exact time at which the estimate allows one more request.

        Assumes no further admissions. Walks the current window and the two
        following ones, where the count state is fully determined.
        """
        t = _exact(timestamp)
        index = self._window_index(t)
        for j in (index, index + 1, index + 2):
            prev, cur = self._rolled(j)
            slack_count = self._limit - 1 - cur
            if slack_count < 0:
                continue
            start = j * self._window
            if prev <= slack_count:
                return max(t, start)
            return start + self._window * (1 - slack_count / prev)
        raise AssertionError("unreachable: window state always admits in two windows")

    def allow(self, timestamp: float) -> Decision:
        """Process one request at ``timestamp`` and return its decision."""
        ts = _timestamp(timestamp, self._last_ts)
        t = _exact(ts)
        index = self._window_index(t)
        if index != self._index:
            self._prev, self._cur = self._rolled(index)
            self._index = index
        self._last_ts = ts

        if self._admits(ts):
            self._cur += 1
            return Decision(ts, True, 0.0, float(self._remaining(ts)))

        candidate = self._earliest_admit(ts)
        retry = float(candidate - t)
        retry = max(retry, math.nextafter(0.0, math.inf))
        retry = _nudge_retry(retry, ts, self._admits)
        return Decision(ts, False, retry, float(self._remaining(ts)))

    def _remaining(self, timestamp: float) -> Fraction:
        return max(self._limit - self._estimate(timestamp), Fraction(0))


def simulate_trace(
    limiter: TokenBucket | SlidingWindowCounter,
    timestamps: Iterable[float],
) -> SimulationResult:
    """Run a bursty request trace through ``limiter``.

    ``timestamps`` must be non-decreasing finite numbers; a violation raises
    :class:`ValueError` at the offending request.
    """
    decisions: list[Decision] = []
    for raw in timestamps:
        decisions.append(limiter.allow(raw))

    total = len(decisions)
    denied = sum(1 for d in decisions if not d.allowed)
    longest = run = 0
    for d in decisions:
        run = 0 if d.allowed else run + 1
        longest = max(longest, run)
    stats = RejectionStats(
        total=total,
        allowed=total - denied,
        denied=denied,
        rejection_rate=(denied / total) if total else 0.0,
        max_consecutive_denied=longest,
    )
    return SimulationResult(decisions=tuple(decisions), stats=stats)
