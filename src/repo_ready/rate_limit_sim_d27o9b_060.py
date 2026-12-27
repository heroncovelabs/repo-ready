"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven by explicit timestamps (seconds, as
``float`` or ``int``); no wall-clock calls are made and only the standard
library is used:

* :class:`TokenBucket` - refills ``rate_per_s`` tokens per second up to
  ``capacity`` tokens.  Each admitted request costs one token, so a full bucket
  absorbs a burst of up to ``capacity`` requests.
* :class:`SlidingWindowCounter` - fixed windows of ``window_s`` seconds.  The
  estimated load at time ``t`` is ``previous * overlap + current`` where
  ``previous``/``current`` are the admitted counts of the previous and current
  windows and ``overlap`` is the share of the previous window that still lies
  within the trailing ``window_s`` seconds.

Exactness
---------
A float timestamp or rate is converted through its shortest round-tripping
decimal representation (``repr``) and all refill / window arithmetic is done in
:class:`fractions.Fraction`.  Ten refills of ``0.1`` therefore give exactly one
token.  A tolerance of ``EPSILON`` tokens absorbs residual drift from float
timestamps accumulated by callers.  The refill clock of a limiter starts at its
first request, so ``initial_tokens`` are not refilled before that request.

Retry-after
-----------
A denied request gets ``retry_after_s``: the smallest float ``r`` (never ``0.0``
for a denial) such that a request arriving at ``now + r`` (computed in float
arithmetic) is admitted.  Requests that come back after exactly
``retry_after_s`` are therefore admitted, including at large timestamps where
float rounding would otherwise lose the last digit.

Validation is fail-closed: invalid parameters, non-finite values, and
non-monotonic timestamps raise :class:`ValueError`.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction
from typing import Callable, Optional, Tuple

__all__ = [
    "EPSILON",
    "Decision",
    "SimulationStats",
    "SimulationReport",
    "TokenBucket",
    "SlidingWindowCounter",
]

EPSILON = Fraction(1, 10**12)
"""Admission tolerance in requests (tokens/count), absorbing float drift."""

_MAX_NUDGE_STEPS = 256


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _exact(value: object, name: str) -> Fraction:
    """Return the exact decimal value of a finite int/float."""
    if not _is_number(value):
        raise ValueError(f"{name} must be a finite int or float, got {value!r}")
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite, got {value!r}")
        return Fraction(repr(value))
    return Fraction(value)  # type: ignore[arg-type]


def _positive(value: object, name: str) -> Fraction:
    exact = _exact(value, name)
    if exact <= 0:
        raise ValueError(f"{name} must be > 0, got {value!r}")
    return exact


def _at_least_one(value: object, name: str) -> Fraction:
    exact = _exact(value, name)
    if exact < 1:
        raise ValueError(
            f"{name} must be >= 1 so at least one request can be admitted, got {value!r}"
        )
    return exact


def _timestamp(value: object) -> Fraction:
    return _exact(value, "timestamp")


def _check_monotonic(previous: Optional[Fraction], current: Fraction, raw: object) -> None:
    if previous is not None and current < previous:
        raise ValueError(
            f"timestamps must be non-decreasing: {raw!r} is before previous {float(previous)!r}"
        )


def _ceil_float(exact: Fraction) -> float:
    """Smallest float that is >= ``exact`` (``exact`` must be >= 0)."""
    candidate = float(exact)
    if Fraction(candidate) < exact:
        candidate = math.nextafter(candidate, math.inf)
    return candidate


def _retry_after(
    now: float,
    admits_at: Callable[[float], bool],
    estimate: Fraction,
) -> float:
    """Float ``r > 0`` such that a request at float ``now + r`` is admitted.

    ``estimate`` is the exact analytic wait.  The search runs over the float
    arrival time ``s = now + r`` (stepping by the ulp of the timestamp, which is
    what determines admission), so it terminates quickly even at large
    timestamps.  Requests retrying after exactly the returned value are admitted.
    """
    if estimate < 0:
        estimate = Fraction(0)
    s = now + _ceil_float(estimate)
    steps = 0
    while not admits_at(s):
        s = math.nextafter(s, math.inf)
        steps += 1
        if steps > _MAX_NUDGE_STEPS:  # pragma: no cover - defensive
            raise RuntimeError("could not compute retry_after_s")
    retry = s - now
    steps = 0
    while not admits_at(now + retry):
        retry = math.nextafter(retry, math.inf)
        steps += 1
        if steps > _MAX_NUDGE_STEPS:  # pragma: no cover - defensive
            raise RuntimeError("could not compute retry_after_s")
    return retry


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``retry_after_s`` is ``0.0`` for admitted requests.  ``remaining`` is the
    capacity left after the decision (tokens for a bucket, or the sliding-window
    headroom ``limit - estimated_load``), clamped at zero.
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationStats:
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


@dataclass(frozen=True)
class SimulationReport:
    decisions: Tuple[Decision, ...]
    stats: SimulationStats


def _stats(decisions: Tuple[Decision, ...]) -> SimulationStats:
    total = len(decisions)
    rejected = sum(1 for d in decisions if not d.allowed)
    allowed = total - rejected
    rate = rejected / total if total else 0.0
    max_retry = max((d.retry_after_s for d in decisions), default=0.0)
    return SimulationStats(
        total=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rate,
        max_retry_after_s=max_retry,
    )


# ---------------------------------------------------------------------------
# Limiters
# ---------------------------------------------------------------------------


class _Limiter:
    """Shared trace handling for the limiters below."""

    _last: Optional[Fraction]

    def request(self, timestamp: float) -> Decision:  # pragma: no cover - abstract
        raise NotImplementedError

    def simulate(self, timestamps: Iterable[float]) -> SimulationReport:
        """Replay a monotonic trace and return per-request decisions and stats.

        The whole trace is validated before any request is applied, so an
        invalid trace leaves the limiter untouched.
        """
        values = list(timestamps)
        previous = self._last
        for raw in values:
            current = _timestamp(raw)
            _check_monotonic(previous, current, raw)
            previous = current
        decisions = tuple(self.request(raw) for raw in values)
        return SimulationReport(decisions=decisions, stats=_stats(decisions))


class TokenBucket(_Limiter):
    """Token bucket refilling ``rate_per_s`` tokens/second up to ``capacity``.

    The bucket starts full unless ``initial_tokens`` is given.
    """

    def __init__(
        self,
        rate_per_s: float,
        capacity: float,
        initial_tokens: Optional[float] = None,
    ) -> None:
        self._rate = _positive(rate_per_s, "rate_per_s")
        self._capacity = _at_least_one(capacity, "capacity")
        if initial_tokens is None:
            self._tokens = self._capacity
        else:
            tokens = _exact(initial_tokens, "initial_tokens")
            if tokens < 0 or tokens > self._capacity:
                raise ValueError("initial_tokens must be within [0, capacity]")
            self._tokens = tokens
        self._last = None

    @property
    def rate_per_s(self) -> float:
        return float(self._rate)

    @property
    def capacity(self) -> float:
        return float(self._capacity)

    def _tokens_at(self, t: Fraction) -> Fraction:
        if self._last is None:
            return self._tokens
        refilled = self._tokens + (t - self._last) * self._rate
        return min(self._capacity, refilled)

    def _admits(self, t: Fraction) -> bool:
        return self._tokens_at(t) >= 1 - EPSILON

    def request(self, timestamp: float) -> Decision:
        t = _timestamp(timestamp)
        _check_monotonic(self._last, t, timestamp)
        tokens = self._tokens_at(t)
        self._last = t
        if tokens >= 1 - EPSILON:
            self._tokens = max(Fraction(0), tokens - 1)
            return Decision(
                timestamp=float(timestamp),
                allowed=True,
                retry_after_s=0.0,
                remaining=float(self._tokens),
            )
        self._tokens = tokens
        now = float(timestamp)
        estimate = (1 - EPSILON - tokens) / self._rate
        retry = _retry_after(
            now,
            lambda x: self._admits(_timestamp(x)),
            estimate,
        )
        return Decision(
            timestamp=now,
            allowed=False,
            retry_after_s=retry,
            remaining=float(max(Fraction(0), tokens)),
        )


class SlidingWindowCounter(_Limiter):
    """Sliding-window counter with fixed windows of ``window_s`` seconds.

    Estimated load at ``t``::

        previous * (1 - elapsed_in_current / window_s) + current

    A request is admitted when ``estimated_load + 1 <= limit`` (within
    ``EPSILON``); admitted requests are counted in the current window.
    """

    def __init__(self, limit: float, window_s: float) -> None:
        self._limit = _at_least_one(limit, "limit")
        self._window = _positive(window_s, "window_s")
        self._index: Optional[int] = None
        self._prev = 0
        self._curr = 0
        self._last = None

    @property
    def limit(self) -> float:
        return float(self._limit)

    @property
    def window_s(self) -> float:
        return float(self._window)

    def _view(self, t: Fraction) -> Tuple[int, Fraction, int]:
        """Window index and (previous, current) counts effective at ``t``."""
        idx = math.floor(t / self._window)
        if self._index is None or idx > self._index + 1:
            return idx, Fraction(0), 0
        if idx == self._index:
            return idx, Fraction(self._prev), self._curr
        return idx, Fraction(self._curr), 0  # idx == self._index + 1

    def _load(self, idx: int, prev: Fraction, curr: int, t: Fraction) -> Fraction:
        elapsed = (t - idx * self._window) / self._window
        return prev * (1 - elapsed) + curr

    def _admits(self, t: Fraction) -> bool:
        idx, prev, curr = self._view(t)
        return self._load(idx, prev, curr, t) <= self._limit - 1 + EPSILON

    def _wait_estimate(self, now: Fraction, idx: int, prev: Fraction, curr: int) -> Fraction:
        """Exact earliest time (>= now) at which the load fits, absent new admissions."""
        threshold = self._limit - 1 + EPSILON
        window_start = idx * self._window
        if prev > 0 and curr <= threshold:
            # Load decays linearly inside the current window down to ``curr``.
            overlap_needed = 1 - (threshold - curr) / prev
            target = window_start + self._window * max(Fraction(0), overlap_needed)
        else:
            # Load at the start of the next window is ``curr``; it decays from there.
            target = (
                window_start
                + self._window
                + self._window * max(Fraction(0), 1 - threshold / curr)
            )
        return max(Fraction(0), target - now)

    def request(self, timestamp: float) -> Decision:
        t = _timestamp(timestamp)
        _check_monotonic(self._last, t, timestamp)
        idx, prev, curr = self._view(t)
        self._index, self._prev, self._curr = idx, int(prev), curr
        self._last = t
        load = self._load(idx, prev, curr, t)
        now = float(timestamp)
        if load <= self._limit - 1 + EPSILON:
            self._curr += 1
            remaining = max(Fraction(0), self._limit - (load + 1))
            return Decision(
                timestamp=now,
                allowed=True,
                retry_after_s=0.0,
                remaining=float(remaining),
            )
        estimate = self._wait_estimate(t, idx, prev, curr)
        retry = _retry_after(
            now,
            lambda x: self._admits(_timestamp(x)),
            estimate,
        )
        return Decision(
            timestamp=now,
            allowed=False,
            retry_after_s=retry,
            remaining=float(max(Fraction(0), self._limit - load)),
        )
