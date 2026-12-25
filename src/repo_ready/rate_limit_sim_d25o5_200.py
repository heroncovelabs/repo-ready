"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven by explicit float timestamps (seconds)
supplied by the caller; no wall-clock calls are made:

* :class:`TokenBucket` - holds up to ``capacity`` tokens, refilled continuously
  at ``rate_per_s`` tokens per second.  Each request costs one token.
* :class:`SlidingWindowCounter` - allows at most ``limit`` requests in a sliding
  window of ``window_s`` seconds, approximated with two fixed windows: the
  estimate is ``previous * overlap + current`` where ``overlap`` is the share of
  the previous fixed window that still overlaps the sliding window.

Arithmetic
----------
Timestamps and parameters are converted exactly to :class:`fractions.Fraction`
so refill and window math is free of accumulated float error (for example ten
refills of ``0.1`` tokens yield one whole token).  Admission tolerates a slack
of :data:`EPSILON` tokens so that a request returning after exactly the
reported ``retry_after_s`` is admitted.  ``retry_after_s`` is a float that is
nudged upward, if needed, until ``now + retry_after_s`` (as computed in float
by the caller) is really admitted; it is therefore always strictly positive
for a denied request.

Traces
------
:func:`simulate` replays a monotonic sequence of timestamps through a limiter
and returns per-request :class:`Decision` objects plus aggregate
:class:`SimulationStats`.  :func:`burst_trace` builds bursty timestamp traces.

Invalid parameters, non-finite values, and non-monotonic timestamps raise
:class:`ValueError` (fail-closed).  Only the Python standard library is used.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Iterable, Sequence, Tuple, Union

__all__ = [
    "EPSILON",
    "Decision",
    "SimulationStats",
    "SimulationResult",
    "TokenBucket",
    "SlidingWindowCounter",
    "simulate",
    "burst_trace",
]

EPSILON = Fraction(1, 10**9)
"""Admission slack, in tokens / requests, absorbing residual rounding."""

_MAX_NUDGE_STEPS = 100_000

Number = Union[int, float]


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``retry_after_s`` is ``0.0`` when allowed; when denied it is the strictly
    positive delay after which ``time_s + retry_after_s`` is admitted.
    ``remaining`` is the capacity left after the decision (tokens for the token
    bucket, admissions for the sliding window).
    """

    time_s: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationStats:
    total: int
    allowed: int
    denied: int
    rejection_rate: float


@dataclass(frozen=True)
class SimulationResult:
    decisions: Tuple[Decision, ...]
    stats: SimulationStats


# ---------------------------------------------------------------------------
# validation helpers
# ---------------------------------------------------------------------------


def _finite_real(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number, got {type(value).__name__}")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return value


def _positive_real(name: str, value: object) -> float:
    value = _finite_real(name, value)
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return value


def _nonnegative_real(name: str, value: object) -> float:
    value = _finite_real(name, value)
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value!r}")
    return value


def _positive_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}")
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value!r}")
    return value


def _check_time(name: str, value: object, floor: Fraction) -> Fraction:
    t = _finite_real(name, value)
    exact = Fraction(t)
    if exact < floor:
        raise ValueError(f"{name} must be monotonic: {t!r} is before {float(floor)!r}")
    return exact


def _float_retry(now: Fraction, exact_wait: Fraction, admits) -> float:
    """Return a float ``r > 0`` such that ``fl(now_f + r)`` is admitted.

    ``admits`` is a predicate on an exact timestamp.  Starts from the exact
    wait rounded to float and nudges the resulting timestamp upward by one ulp
    at a time until the predicate holds and the caller's float addition
    reproduces that timestamp.
    """
    now_f = float(now)
    target = now_f + float(exact_wait)
    for _ in range(_MAX_NUDGE_STEPS):
        r = target - now_f
        if r > 0 and now_f + r == target and admits(Fraction(target)):
            return r
        target = math.nextafter(target, math.inf)
    raise RuntimeError("could not find a float retry_after_s that admits the request")


# ---------------------------------------------------------------------------
# limiters
# ---------------------------------------------------------------------------


class TokenBucket:
    """Token bucket with continuous refill.

    Starts full at ``start_s``.  ``try_acquire(t)`` refills to ``t`` and then
    takes one token if at least ``1 - EPSILON`` is available.
    """

    def __init__(self, capacity: Number, rate_per_s: Number, start_s: Number = 0.0) -> None:
        self.capacity = Fraction(_positive_real("capacity", capacity))
        self.rate_per_s = Fraction(_positive_real("rate_per_s", rate_per_s))
        self._last = Fraction(_finite_real("start_s", start_s))
        self._tokens = self.capacity

    def _tokens_at(self, t: Fraction) -> Fraction:
        refilled = self._tokens + (t - self._last) * self.rate_per_s
        return min(self.capacity, refilled)

    def _admits(self, t: Fraction) -> bool:
        return self._tokens_at(t) >= 1 - EPSILON

    def try_acquire(self, time_s: Number) -> Decision:
        t = _check_time("time_s", time_s, self._last)
        available = self._tokens_at(t)
        self._last = t
        if available >= 1 - EPSILON:
            self._tokens = max(available - 1, Fraction(0))
            return Decision(float(time_s), True, 0.0, float(self._tokens))
        self._tokens = available
        needed = 1 - available
        exact_wait = (needed - EPSILON) / self.rate_per_s
        retry = _float_retry(t, exact_wait, self._admits)
        return Decision(float(time_s), False, retry, float(available))


class SlidingWindowCounter:
    """Sliding-window counter over two fixed windows of ``window_s`` seconds.

    At most ``limit`` requests are admitted per sliding window.  The estimate at
    time ``t`` is ``previous * (1 - elapsed_fraction) + current``.
    """

    def __init__(self, limit: int, window_s: Number) -> None:
        self.limit = _positive_int("limit", limit)
        self.window_s = Fraction(_positive_real("window_s", window_s))
        self._index = 0  # index of the fixed window holding the last request
        self._prev = 0
        self._cur = 0
        self._last = Fraction(0)

    def _rolled(self, t: Fraction) -> Tuple[int, int, int]:
        """Return (index, previous, current) after advancing to time ``t``."""
        index = math.floor(t / self.window_s)
        if index == self._index:
            return index, self._prev, self._cur
        if index == self._index + 1:
            return index, self._cur, 0
        return index, 0, 0

    def _estimate(self, index: int, prev: int, cur: int, t: Fraction) -> Fraction:
        elapsed = (t - index * self.window_s) / self.window_s
        return prev * (1 - elapsed) + cur

    def _admits(self, t: Fraction) -> bool:
        index, prev, cur = self._rolled(t)
        est = self._estimate(index, prev, cur, t)
        return est <= self.limit - 1 + EPSILON

    def _earliest_admit(self, now: Fraction) -> Fraction:
        """Exact earliest time >= ``now`` at which a request would be admitted."""
        index, prev, cur = self._rolled(now)
        for _ in range(3):
            # previous-window share admissible now: est <= limit - 1 + EPSILON
            need = self.limit - 1 - cur + EPSILON
            if need < 0:
                # Current window already holds ``limit`` requests: wait for the next.
                index, prev, cur = index + 1, cur, 0
                continue
            window_start = index * self.window_s
            lower = max(now, window_start)
            if prev <= need:
                return lower
            return window_start + (1 - need / prev) * self.window_s
        raise RuntimeError("sliding window retry search did not converge")

    def try_acquire(self, time_s: Number) -> Decision:
        t = _check_time("time_s", time_s, self._last)
        index, prev, cur = self._rolled(t)
        self._last = t
        est = self._estimate(index, prev, cur, t)
        if est <= self.limit - 1 + EPSILON:
            cur += 1
            self._index, self._prev, self._cur = index, prev, cur
            remaining = max(Fraction(0), self.limit - self._estimate(index, prev, cur, t))
            return Decision(float(time_s), True, 0.0, float(remaining))
        self._index, self._prev, self._cur = index, prev, cur
        remaining = max(Fraction(0), self.limit - est)
        exact_wait = self._earliest_admit(t) - t
        retry = _float_retry(t, exact_wait, self._admits)
        return Decision(float(time_s), False, retry, float(remaining))


# ---------------------------------------------------------------------------
# traces
# ---------------------------------------------------------------------------


def simulate(limiter, timestamps: Iterable[Number]) -> SimulationResult:
    """Replay monotonic ``timestamps`` through ``limiter`` and aggregate results.

    The limiter is mutated; pass a freshly constructed limiter per trace.
    """
    decisions = []
    for ts in timestamps:
        decisions.append(limiter.try_acquire(ts))
    total = len(decisions)
    allowed = sum(1 for d in decisions if d.allowed)
    denied = total - allowed
    rate = denied / total if total else 0.0
    stats = SimulationStats(total=total, allowed=allowed, denied=denied, rejection_rate=rate)
    return SimulationResult(decisions=tuple(decisions), stats=stats)


def burst_trace(bursts: Sequence[Tuple[Number, int, Number]]) -> Tuple[float, ...]:
    """Build a timestamp trace from bursts of ``(start_s, count, spacing_s)``.

    Burst ``i`` yields ``start_s + k * spacing_s`` for ``k`` in ``range(count)``.
    The combined trace must be non-decreasing; otherwise ``ValueError`` is raised.
    """
    out = []
    floor = Fraction(0)
    for start_s, count, spacing_s in bursts:
        start = _finite_real("start_s", start_s)
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError(f"count must be a non-negative integer, got {count!r}")
        spacing = _nonnegative_real("spacing_s", spacing_s)
        for k in range(count):
            ts = start + k * spacing
            floor = _check_time("timestamp", ts, floor)
            out.append(ts)
    return tuple(out)
