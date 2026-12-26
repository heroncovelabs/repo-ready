"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven by explicit float timestamps (seconds)
supplied by the caller.  Nothing reads the wall clock, so every run is
reproducible:

* :class:`TokenBucket` holds up to ``capacity`` tokens and refills at ``rate``
  tokens per second.  A request costing ``cost`` tokens is admitted when that
  many tokens are available.  A full bucket absorbs a burst of up to
  ``capacity`` requests.
* :class:`SlidingWindowCounter` allows ``limit`` requests per ``window_s``
  seconds using two fixed windows.  For a time ``t`` inside the current window
  the estimated count is ``previous * (1 - elapsed_fraction) + current``, where
  ``previous`` is the admitted count of the prior window.

Each request returns a :class:`Decision` with the allow/deny outcome, the
``retry_after_s`` for denied requests (never ``0.0`` on a denial), and the
remaining allowance.  :func:`simulate_token_bucket` and
:func:`simulate_sliding_window` run a whole trace and aggregate
:class:`RejectionStats`.

Precision
---------
Float timestamps are not exact.  Comparisons therefore allow a tolerance of a
few units in the last place of the timestamp (scaled into tokens or window
fractions) plus a tiny absolute epsilon.  A request that returns exactly
``retry_after_s`` seconds after a denial is admitted, and ten refills of
``0.1`` seconds at rate ``1.0`` yield one whole token.

Validation
----------
Invalid rates, capacities, limits, windows, costs or non-monotonic or
non-finite timestamps raise :class:`ValueError`.  Only the standard library is
used.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Union

__all__ = [
    "Decision",
    "RejectionStats",
    "SimulationResult",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate_sliding_window",
    "simulate_token_bucket",
]

# Absolute slack, in tokens or requests, for comparisons on float state.
_AMOUNT_EPS = 1e-9
# Number of timestamp ulps treated as float noise.
_TIME_ULPS = 4.0

TraceItem = Union[float, tuple[float, float]]


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request.

    ``retry_after_s`` is ``0.0`` for admitted requests and strictly positive
    for denied ones.  ``remaining`` is the tokens (token bucket) or allowance
    (sliding window) left after the decision.
    """

    time: float
    cost: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class RejectionStats:
    """Aggregate counts for a simulated trace."""

    total: int
    allowed: int
    denied: int
    rejection_rate: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions and aggregate statistics for a trace."""

    decisions: tuple[Decision, ...]
    stats: RejectionStats


def _finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return result


def _positive(value: object, name: str) -> float:
    result = _finite(value, name)
    if result <= 0.0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return result


def _time_tolerance(t: float) -> float:
    """Seconds of float noise expected when timestamps around ``t`` are added."""
    return _TIME_ULPS * math.ulp(max(abs(t), 1.0))


def _check_time(t: object, previous: float, name: str = "timestamp") -> float:
    result = _finite(t, name)
    if result < previous:
        raise ValueError(
            f"{name} must be monotonic: {result!r} is before {previous!r}"
        )
    return result


class TokenBucket:
    """Token bucket refilled at ``rate`` tokens/second up to ``capacity``.

    The bucket starts full at time ``start``.
    """

    def __init__(self, rate: float, capacity: float, *, start: float = 0.0) -> None:
        self._rate = _positive(rate, "rate")
        self._capacity = _positive(capacity, "capacity")
        self._last = _finite(start, "start")
        self._tokens = self._capacity

    @property
    def rate(self) -> float:
        return self._rate

    @property
    def capacity(self) -> float:
        return self._capacity

    def request(self, t: float, cost: float = 1.0) -> Decision:
        """Process a request at time ``t`` costing ``cost`` tokens."""
        t = _check_time(t, self._last)
        cost = _positive(cost, "cost")
        if cost > self._capacity:
            raise ValueError(
                f"cost {cost!r} exceeds bucket capacity {self._capacity!r}"
            )
        refilled = self._tokens + self._rate * (t - self._last)
        available = min(self._capacity, refilled)
        self._last = t
        # The tolerance only influences the comparison; stored state stays exact
        # so repeated calls do not accumulate phantom tokens.
        slack = self._rate * _time_tolerance(t) + _AMOUNT_EPS
        if available + slack >= cost:
            self._tokens = max(0.0, available - cost)
            return Decision(t, cost, True, 0.0, self._tokens)
        self._tokens = available
        retry_after = (cost - available) / self._rate
        return Decision(t, cost, False, retry_after, available)


class SlidingWindowCounter:
    """Sliding-window counter allowing ``limit`` requests per ``window_s``.

    Windows are fixed and start at ``start``.  The estimate for time ``t`` in
    window ``w`` is ``previous * (1 - f) + current`` where ``f`` is the elapsed
    fraction of ``w`` at ``t``.
    """

    def __init__(self, limit: int, window_s: float, *, start: float = 0.0) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError(f"limit must be an integer, got {limit!r}")
        if limit < 1:
            raise ValueError(f"limit must be at least 1, got {limit!r}")
        self._limit = limit
        self._window = _positive(window_s, "window_s")
        self._start = _finite(start, "start")
        self._last = self._start
        self._index = 0
        self._previous = 0.0
        self._current = 0.0

    @property
    def limit(self) -> int:
        return self._limit

    @property
    def window_s(self) -> float:
        return self._window

    def _window_start(self, index: int) -> float:
        return self._start + index * self._window

    def _roll(self, t: float) -> None:
        q = (t - self._start) / self._window
        index = math.floor(q + max(_AMOUNT_EPS, _time_tolerance(t) / self._window))
        if index > self._index:
            self._previous = self._current if index == self._index + 1 else 0.0
            self._current = 0.0
            self._index = index

    def _fraction(self, t: float, index: int) -> float:
        f = (t - self._window_start(index)) / self._window
        return min(1.0, max(0.0, f))

    def _count(self, t: float) -> float:
        f = self._fraction(t, self._index)
        return self._previous * (1.0 - f) + self._current

    def request(self, t: float, cost: float = 1.0) -> Decision:
        """Process a request at time ``t`` costing ``cost`` requests."""
        t = _check_time(t, self._last)
        cost = _positive(cost, "cost")
        if cost > self._limit:
            raise ValueError(f"cost {cost!r} exceeds limit {self._limit!r}")
        self._last = t
        self._roll(t)
        # Lenient by the time tolerance: a request at the exact boundary
        # returned by retry_after_s is admitted despite float noise.
        f_tol = _time_tolerance(t) / self._window
        f = min(1.0, self._fraction(t, self._index) + f_tol)
        estimate = self._previous * (1.0 - f) + self._current
        if estimate + cost <= self._limit + _AMOUNT_EPS:
            self._current += cost
            remaining = max(0.0, self._limit - (estimate + cost))
            return Decision(t, cost, True, 0.0, remaining)

        fit_time = self._earliest_fit_time(cost)
        retry_after = max(fit_time - t, math.ulp(max(abs(t), 1.0)))
        remaining = max(0.0, self._limit - estimate)
        return Decision(t, cost, False, retry_after, remaining)

    def _earliest_fit_time(self, cost: float) -> float:
        """Earliest time at which ``cost`` fits, assuming no further admissions."""
        room = self._limit - cost
        if self._current <= room + _AMOUNT_EPS:
            # Still inside the current window: the previous window's weight
            # must decay until previous * (1 - f) <= room - current.
            spare = room - self._current
            f_needed = 1.0 - spare / self._previous if self._previous > 0 else 0.0
            f_needed = min(1.0, max(0.0, f_needed))
            return self._window_start(self._index) + f_needed * self._window
        # The current window alone already exceeds the room, so the earliest fit
        # is inside the next window, where the old current count is "previous".
        f_needed = 1.0 - room / self._current
        f_needed = min(1.0, max(0.0, f_needed))
        return self._window_start(self._index + 1) + f_needed * self._window


def _unpack(item: TraceItem) -> tuple[float, float]:
    if isinstance(item, tuple):
        if len(item) != 2:
            raise ValueError(f"trace item must be (timestamp, cost), got {item!r}")
        return _finite(item[0], "timestamp"), _finite(item[1], "cost")
    return _finite(item, "timestamp"), 1.0


def _run(limiter: TokenBucket | SlidingWindowCounter, trace: Iterable[TraceItem]) -> SimulationResult:
    decisions: list[Decision] = []
    for item in trace:
        t, cost = _unpack(item)
        decisions.append(limiter.request(t, cost))
    total = len(decisions)
    allowed = sum(1 for d in decisions if d.allowed)
    denied = total - allowed
    rate = denied / total if total else 0.0
    return SimulationResult(
        tuple(decisions),
        RejectionStats(total=total, allowed=allowed, denied=denied, rejection_rate=rate),
    )


def simulate_token_bucket(
    rate: float,
    capacity: float,
    trace: Iterable[TraceItem],
    *,
    start: float = 0.0,
) -> SimulationResult:
    """Run a trace through a new :class:`TokenBucket`.

    Each trace item is a timestamp (cost 1.0) or a ``(timestamp, cost)`` pair.
    """
    return _run(TokenBucket(rate, capacity, start=start), trace)


def simulate_sliding_window(
    limit: int,
    window_s: float,
    trace: Iterable[TraceItem],
    *,
    start: float = 0.0,
) -> SimulationResult:
    """Run a trace through a new :class:`SlidingWindowCounter`.

    Each trace item is a timestamp (cost 1.0) or a ``(timestamp, cost)`` pair.
    """
    return _run(SlidingWindowCounter(limit, window_s, start=start), trace)
