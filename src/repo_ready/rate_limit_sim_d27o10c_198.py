"""Deterministic rate-limit simulators: token bucket and sliding-window counter.

All time is supplied explicitly as float timestamps (seconds); no wall-clock
calls are made. Arithmetic is exact: each float is interpreted via its shortest
round-trip decimal representation (``repr``) and converted to ``Fraction``, so
``0.1`` means exactly one tenth and ten refills of ``0.1`` at rate ``1.0``
yield exactly one token. ``retry_after_s`` is nudged upward (in float ulps) if
needed so that a caller who resubmits at ``timestamp + retry_after_s`` (in
float arithmetic) is admitted.

Invalid parameters and non-monotonic traces fail closed with ``ValueError``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Iterable, Optional, Union

Number = Union[int, float]

__all__ = [
    "Decision",
    "RejectionStats",
    "SimulationResult",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate_trace",
]


def _finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite real number, got {value!r}")
    f = float(value)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return f


def _positive(value: object, name: str) -> float:
    f = _finite(value, name)
    if f <= 0.0:
        raise ValueError(f"{name} must be > 0, got {value!r}")
    return f


def _exact(value: float) -> Fraction:
    """Exact rational for the shortest decimal representation of a float."""
    return Fraction(repr(float(value)))


def _nudge_retry(now_f: float, target: Fraction, admits) -> float:
    """Smallest float retry r (approximately) such that admits(now_f + r).

    ``target`` is the exact time at which admission first becomes possible.
    ``admits`` takes a float timestamp and reports whether a request arriving
    at that timestamp would be admitted.
    """
    # First float timestamp at or after the exact target.
    s = float(target)
    while Fraction(repr(s)) < target:
        s = math.nextafter(s, math.inf)
    while True:
        prev = math.nextafter(s, -math.inf)
        if Fraction(repr(prev)) >= target and prev > now_f:
            s = prev
        else:
            break
    r = s - now_f
    if r <= 0.0:
        r = math.nextafter(0.0, math.inf)
    # Guard against float rounding of now_f + r; each step is one ulp of r.
    while not admits(now_f + r):
        r = math.nextafter(r, math.inf)
    return r


@dataclass(frozen=True)
class Decision:
    """Outcome of one request against a limiter."""

    time_s: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class RejectionStats:
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


@dataclass(frozen=True)
class SimulationResult:
    decisions: tuple
    stats: RejectionStats


class TokenBucket:
    """Token bucket refilling at ``rate`` tokens/second up to ``capacity``.

    The bucket starts full at ``start_s``. Each ``offer`` at time ``t`` refills
    by ``(t - last) * rate`` (capped at capacity) and admits when at least
    ``cost`` tokens are available.
    """

    def __init__(self, rate: Number, capacity: Number, start_s: Number = 0.0) -> None:
        self._rate = _exact(_positive(rate, "rate"))
        self._capacity = _exact(_positive(capacity, "capacity"))
        start = _finite(start_s, "start_s")
        self._last_f = start
        self._last = _exact(start)
        self._tokens = self._capacity

    @property
    def tokens(self) -> float:
        return float(self._tokens)

    def _refilled(self, t: Fraction) -> Fraction:
        return min(self._capacity, self._tokens + (t - self._last) * self._rate)

    def _admits_at(self, cost: Fraction, t_f: float) -> bool:
        return self._refilled(_exact(t_f)) >= cost

    def offer(self, t: Number, cost: Number = 1.0) -> Decision:
        """Process one request at time ``t`` costing ``cost`` tokens."""
        t_f = _finite(t, "timestamp")
        cost_f = _positive(cost, "cost")
        cost_x = _exact(cost_f)
        if cost_x > self._capacity:
            raise ValueError(f"cost {cost!r} exceeds capacity {float(self._capacity)!r}")
        if t_f < self._last_f:
            raise ValueError(
                f"non-monotonic timestamp {t_f!r} is earlier than last {self._last_f!r}"
            )
        t_x = _exact(t_f)
        available = self._refilled(t_x)
        if available >= cost_x:
            self._tokens = available - cost_x
            self._last, self._last_f = t_x, t_f
            return Decision(t_f, True, 0.0, float(self._tokens))

        self._tokens = available
        self._last, self._last_f = t_x, t_f
        target = t_x + (cost_x - available) / self._rate
        retry = _nudge_retry(t_f, target, lambda x: self._admits_at(cost_x, x))
        return Decision(t_f, False, retry, float(available))


class SlidingWindowCounter:
    """Sliding-window counter over fixed windows of ``window_s`` seconds.

    For a request at time ``t`` in window ``k`` (starting at ``k * window_s``),
    the estimate is ``prev * (1 - elapsed/window_s) + curr`` where ``prev`` and
    ``curr`` are admitted counts in the previous and current fixed windows.
    A request is admitted when ``estimate + 1 <= limit``.
    """

    def __init__(self, limit: int, window_s: Number, start_s: Number = 0.0) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError(f"limit must be a positive integer, got {limit!r}")
        self._limit = limit
        self._window = _exact(_positive(window_s, "window_s"))
        start = _finite(start_s, "start_s")
        self._last_f = start
        self._cur_index = self._index(_exact(start))
        self._prev = 0
        self._curr = 0

    def _index(self, t: Fraction) -> int:
        return math.floor(t / self._window)

    def _view(self, k: int) -> tuple:
        """(prev, curr) counts as seen from window ``k`` (k >= current index)."""
        if k == self._cur_index:
            return self._prev, self._curr
        if k == self._cur_index + 1:
            return self._curr, 0
        return 0, 0

    def _estimate(self, t: Fraction) -> Fraction:
        k = self._index(t)
        prev, curr = self._view(k)
        elapsed = t - k * self._window
        return prev * (1 - elapsed / self._window) + curr

    def _admits_at(self, t_f: float) -> bool:
        return self._estimate(_exact(t_f)) + 1 <= self._limit

    def _first_admissible(self, t: Fraction) -> Fraction:
        """Exact earliest time >= t at which a request would be admitted."""
        k = self._index(t)
        limit = self._limit
        for j in range(k, k + 3):
            prev, curr = self._view(j)
            start = j * self._window
            end = start + self._window
            if curr + 1 > limit:
                continue
            if prev == 0:
                candidate = start
            else:
                # Need prev * (1 - x) <= limit - 1 - curr, x = elapsed/window.
                x = 1 - Fraction(limit - 1 - curr) / prev
                candidate = start + self._window * max(x, 0)
            if candidate < end:
                return max(candidate, t)
        raise AssertionError("unreachable: window counter always frees within 2 windows")

    def offer(self, t: Number) -> Decision:
        """Process one request at time ``t``."""
        t_f = _finite(t, "timestamp")
        if t_f < self._last_f:
            raise ValueError(
                f"non-monotonic timestamp {t_f!r} is earlier than last {self._last_f!r}"
            )
        t_x = _exact(t_f)
        k = self._index(t_x)
        if k > self._cur_index:
            self._prev, self._curr = self._view(k)
            self._cur_index = k
        self._last_f = t_f

        est = self._estimate(t_x)
        if est + 1 <= self._limit:
            self._curr += 1
            remaining = float(max(Fraction(0), self._limit - (est + 1)))
            return Decision(t_f, True, 0.0, remaining)

        target = self._first_admissible(t_x)
        retry = _nudge_retry(t_f, target, self._admits_at)
        remaining = float(max(Fraction(0), self._limit - est))
        return Decision(t_f, False, retry, remaining)


def simulate_trace(limiter, timestamps: Iterable[Number]) -> SimulationResult:
    """Run ``limiter.offer`` over a trace of request timestamps.

    The trace is validated up front: every timestamp must be finite and the
    sequence must be non-decreasing; otherwise ``ValueError`` is raised before
    the limiter is touched.
    """
    trace = [_finite(t, "timestamp") for t in timestamps]
    for prev, cur in zip(trace, trace[1:]):
        if cur < prev:
            raise ValueError(f"non-monotonic trace: {cur!r} follows {prev!r}")
    decisions = tuple(limiter.offer(t) for t in trace)
    total = len(decisions)
    allowed = sum(1 for d in decisions if d.allowed)
    rejected = total - allowed
    stats = RejectionStats(
        total=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=(rejected / total) if total else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
    return SimulationResult(decisions=decisions, stats=stats)
