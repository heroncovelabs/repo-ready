"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven purely by explicit float timestamps
(no wall-clock calls) and using only the standard library:

* :class:`TokenBucket` refills continuously at ``rate_per_s`` tokens per second
  up to ``capacity`` tokens; each admitted request consumes one token.
* :class:`SlidingWindowCounter` keeps two fixed windows of ``window_s`` seconds.
  The estimate for the current time is the previous window's count multiplied
  by the share of it that still overlaps the sliding window, plus the count
  admitted so far in the current window.  A request is admitted while the
  estimate plus one stays within ``limit``.

Every decision reports ``retry_after_s``: for a denied request it is a
duration ``d`` such that a request arriving at ``now + d`` is admitted (never
``0.0``).  The value is verified against the same admission check the limiter
uses, so the boundary is honoured even under float rounding.  Admission
tolerates rounding errors of a few ulps of the timestamp magnitude, so ten
refills of ``0.1`` yield one whole token.

:func:`simulate_trace` runs a monotonic trace of request timestamps through a
limiter and returns per-request decisions plus aggregate rejection statistics.

Invalid parameters, non-finite or non-numeric timestamps and non-monotonic
traces raise ``ValueError`` (fail-closed).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Union

__all__ = [
    "Decision",
    "SimulationResult",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate_trace",
]

_ABS_TOL = 1e-9
_ULP_FACTOR = 4.0
_MAX_NUDGE_STEPS = 10_000

Number = Union[int, float]


@dataclass(frozen=True)
class Decision:
    """Outcome of one request at ``timestamp``.

    ``remaining`` is the quota left after the decision (tokens for a bucket,
    admissions left in the sliding window for a counter).  ``retry_after_s``
    is ``0.0`` when allowed.
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions and aggregate rejection statistics."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    denied: int
    rejection_rate: float


# ---------------------------------------------------------------------------
# validation helpers
# ---------------------------------------------------------------------------


def _is_real(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _positive_finite(name: str, value: object) -> float:
    if not _is_real(value) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return float(value)


def _finite_time(value: object, name: str = "timestamp") -> float:
    if not _is_real(value) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def _check_monotonic(now: float, last: float | None) -> None:
    if last is not None and now < last:
        raise ValueError("timestamps must be monotonic non-decreasing")


def _tolerance(t: float, scale: float) -> float:
    """Admission slack: absolute epsilon plus a few ulps of ``t`` times ``scale``."""
    return _ABS_TOL + _ULP_FACTOR * math.ulp(abs(t)) * scale


def _find_retry(
    start_t: float, now: float, admits: Callable[[float], bool]
) -> float:
    """Smallest float-nudged duration ``d`` with ``admits(now + d)`` true.

    Starts at ``start_t`` (an analytic estimate of the admission instant) and
    steps the absolute instant upward by one ulp at a time until the caller's
    own expression ``now + d`` is admitted.
    """
    t = start_t
    for _ in range(_MAX_NUDGE_STEPS):
        d = t - now
        if d > 0 and admits(now + d):
            return d
        t = math.nextafter(t, math.inf)
    raise RuntimeError("could not compute a valid retry_after_s")


# ---------------------------------------------------------------------------
# token bucket
# ---------------------------------------------------------------------------


class TokenBucket:
    """Continuously refilled token bucket, starting full at ``start_ts``."""

    def __init__(
        self, rate_per_s: Number, capacity: Number, start_ts: Number = 0.0
    ) -> None:
        self.rate_per_s = _positive_finite("rate_per_s", rate_per_s)
        self.capacity = _positive_finite("capacity", capacity)
        self._tokens = self.capacity
        self._last: float = _finite_time(start_ts, "start_ts")

    @property
    def last_ts(self) -> float:
        """Timestamp of the most recent decision (or ``start_ts``)."""
        return self._last

    @property
    def tokens(self) -> float:
        """Tokens as of the most recent decision."""
        return self._tokens

    def _refilled(self, t: float) -> float:
        elapsed = t - self._last
        return min(self.capacity, self._tokens + elapsed * self.rate_per_s)

    def _admits(self, t: float) -> bool:
        return self._refilled(t) + _tolerance(t, self.rate_per_s) >= 1.0

    def allow(self, now: Number) -> Decision:
        """Decide one request arriving at ``now``."""
        t = _finite_time(now, "now")
        _check_monotonic(t, self._last)
        tokens = self._refilled(t)
        tol = _tolerance(t, self.rate_per_s)
        if abs(tokens - round(tokens)) <= tol:
            tokens = float(round(tokens))
        allowed = tokens + tol >= 1.0
        self._last = t
        if allowed:
            tokens = max(0.0, tokens - 1.0)
            self._tokens = tokens
            return Decision(t, True, 0.0, tokens)
        self._tokens = tokens
        deficit = 1.0 - tokens
        start = t + deficit / self.rate_per_s
        retry = _find_retry(start, t, self._admits)
        return Decision(t, False, retry, tokens)


# ---------------------------------------------------------------------------
# sliding window counter
# ---------------------------------------------------------------------------


class SlidingWindowCounter:
    """Sliding-window counter over two fixed windows of ``window_s`` seconds."""

    def __init__(
        self, limit: int, window_s: Number, start_ts: Number = 0.0
    ) -> None:
        if not _is_real(limit) or isinstance(limit, float) or limit < 1:
            raise ValueError("limit must be an integer >= 1")
        self.limit = int(limit)
        self.window_s = _positive_finite("window_s", window_s)
        self._last: float = _finite_time(start_ts, "start_ts")
        self._idx = math.floor(self._last / self.window_s)
        self._cur = 0
        self._prev = 0

    @property
    def last_ts(self) -> float:
        """Timestamp of the most recent decision (or ``start_ts``)."""
        return self._last

    def _estimate(self, t: float) -> tuple[float, float]:
        """Return ``(estimate, prev_weight_term)`` for time ``t``.

        ``t`` must not precede the current window index; only the state of the
        current window is used, so this is side-effect free.
        """
        idx_t = math.floor(t / self.window_s)
        if idx_t == self._idx:
            prev, cur = self._prev, self._cur
        elif idx_t == self._idx + 1:
            prev, cur = self._cur, 0
        else:
            prev, cur = 0, 0
        frac = (t - idx_t * self.window_s) / self.window_s
        weight = min(1.0, max(0.0, 1.0 - frac))
        return prev * weight + cur, float(prev)

    def _admits(self, t: float) -> bool:
        est, prev = self._estimate(t)
        tol = _ABS_TOL + _ULP_FACTOR * math.ulp(abs(t)) * (prev + 1.0) / self.window_s
        return est + 1.0 <= self.limit + tol

    def _remaining(self, t: float) -> float:
        est, _ = self._estimate(t)
        left = max(0.0, float(self.limit) - est)
        nearest = round(left)
        if abs(left - nearest) <= _ABS_TOL:
            left = float(nearest)
        return left

    def allow(self, now: Number) -> Decision:
        """Decide one request arriving at ``now``."""
        t = _finite_time(now, "now")
        _check_monotonic(t, self._last)
        self._last = t
        idx = math.floor(t / self.window_s)
        if idx > self._idx:
            self._prev = self._cur if idx == self._idx + 1 else 0
            self._cur = 0
            self._idx = idx
        if self._admits(t):
            self._cur += 1
            return Decision(t, True, 0.0, self._remaining(t))
        start = self._next_admissible_start(t)
        retry = _find_retry(start, t, self._admits)
        return Decision(t, False, retry, self._remaining(t))

    def _next_admissible_start(self, t: float) -> float:
        """Analytic earliest instant at which a request would be admitted."""
        w = self.window_s
        slack = self.limit - 1 - self._cur
        if self._prev > 0 and slack >= 0:
            # Still in the current window: prev * (1 - f) must drop to slack.
            return self._idx * w + w * (1.0 - slack / self._prev)
        start = (self._idx + 1) * w
        if self._cur > self.limit - 1:
            # Previous window's contribution must fall to limit - 1.
            start += w * (1.0 - (self.limit - 1) / self._cur)
        return max(start, t)


# ---------------------------------------------------------------------------
# trace simulation
# ---------------------------------------------------------------------------


def simulate_trace(
    limiter: TokenBucket | SlidingWindowCounter, timestamps: Iterable[Number]
) -> SimulationResult:
    """Run a monotonic request trace through ``limiter``.

    The whole trace is validated before any request is applied, so a bad
    trace leaves the limiter untouched.
    """
    trace = [_finite_time(t, "trace timestamp") for t in timestamps]
    previous = limiter.last_ts
    for t in trace:
        _check_monotonic(t, previous)
        previous = t

    decisions = tuple(limiter.allow(t) for t in trace)
    total = len(decisions)
    allowed = sum(1 for d in decisions if d.allowed)
    denied = total - allowed
    rate = denied / total if total else 0.0
    return SimulationResult(decisions, total, allowed, denied, rate)
