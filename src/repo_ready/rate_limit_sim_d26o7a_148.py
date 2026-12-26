"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven by explicit timestamps (seconds as
floats or ints); no wall-clock functions are ever called:

* :class:`TokenBucket` holds up to ``capacity`` tokens, refills at
  ``rate_per_s`` tokens per second and starts full, so bursts up to the
  capacity are absorbed.
* :class:`SlidingWindowCounter` keeps two fixed windows of ``window_s``
  seconds.  The estimate for the current instant is
  ``previous_count * overlap + current_count`` where ``overlap`` is the share
  of the previous window that still overlaps the sliding window.  At most
  ``limit`` requests are admitted per estimate.

Precision model
---------------
Float inputs are read through their shortest ``repr`` and rounded to 15
significant digits, then all arithmetic is exact (:class:`fractions.Fraction`).
This makes ten refills of ``0.1`` give exactly one token, and rates such as
``0.3`` or ``1.1`` behave as the decimal values written.

``retry_after_s`` is the exact time until the request would be admitted,
rounded up to a float such that a caller computing ``timestamp + retry_after_s``
in float arithmetic is admitted at that time.  A denied request therefore never
receives ``0.0``.

Invalid parameters, non-finite numbers, booleans and non-monotonic timestamps
raise :class:`ValueError` (fail-closed); a failed call leaves the limiter
unchanged.

Only the Python standard library is used.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from decimal import ROUND_HALF_EVEN, Context, Decimal
from fractions import Fraction
from typing import Union

__all__ = [
    "Decision",
    "SimulationResult",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate",
]

_SIG_DIGITS = 15
_CONTEXT = Context(prec=_SIG_DIGITS, rounding=ROUND_HALF_EVEN)
_MAX_NUDGES = 200

Number = Union[int, float]
TraceItem = Union[Number, tuple[Number, Number]]


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``remaining`` is the tokens left after a token-bucket request, or the
    headroom left under the limit after a sliding-window request.  Both are
    reported after the decision and clamped at zero.
    """

    allowed: bool
    timestamp_s: float
    cost: float
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions plus aggregate rejection statistics."""

    decisions: tuple[Decision, ...]
    requests: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


def _exact_time(value: object, name: str) -> Fraction:
    """Validate a finite real number and return it as an exact fraction."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite, got {value!r}")
        return Fraction(_CONTEXT.plus(Decimal(repr(value))))
    return Fraction(value)


def _positive(value: object, name: str) -> Fraction:
    exact = _exact_time(value, name)
    if exact <= 0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return exact


def _nudged_retry(
    now: float,
    target: Fraction,
    admits: Callable[[float], bool],
) -> float:
    """Return the smallest float-ish wait so that ``now + wait`` is admitted.

    Starts from the exact wait ``target - now`` rounded to a float and bumps
    it upward by growing ULP-sized steps until the caller's float sum lands in
    an admitting state.
    """
    wait = float(target - _exact_time(now, "timestamp"))
    if wait <= 0.0:
        wait = math.ulp(0.0)
    step = math.ulp(wait)
    for _ in range(_MAX_NUDGES):
        if admits(now + wait):
            return wait
        wait += step
        step *= 2.0
    raise RuntimeError("could not compute an admissible retry_after_s")


class _Limiter:
    """Shared monotonic-clock bookkeeping."""

    def __init__(self, start_s: Number) -> None:
        self._last: Fraction = _exact_time(start_s, "start_s")

    def _check_time(self, timestamp: Number) -> Fraction:
        exact = _exact_time(timestamp, "timestamp")
        if exact < self._last:
            raise ValueError(
                f"timestamp {timestamp!r} is earlier than the last seen time"
            )
        return exact


class TokenBucket(_Limiter):
    """Token bucket with explicit timestamps.

    Starts full at ``start_s`` so an initial burst up to ``capacity`` is
    admitted immediately.
    """

    def __init__(
        self,
        rate_per_s: Number,
        capacity: Number,
        start_s: Number = 0.0,
    ) -> None:
        self._rate = _positive(rate_per_s, "rate_per_s")
        self._capacity = _positive(capacity, "capacity")
        super().__init__(start_s)
        self._tokens: Fraction = self._capacity

    def _refilled(self, exact_now: Fraction) -> Fraction:
        return min(
            self._capacity,
            self._tokens + (exact_now - self._last) * self._rate,
        )

    def try_acquire(self, timestamp: Number, cost: Number = 1.0) -> Decision:
        """Admit or deny a request of ``cost`` tokens at ``timestamp``."""
        needed = _positive(cost, "cost")
        if needed > self._capacity:
            raise ValueError(
                f"cost {cost!r} exceeds bucket capacity {float(self._capacity)!r}"
            )
        now = self._check_time(timestamp)
        tokens = self._refilled(now)
        if tokens >= needed:
            self._tokens = tokens - needed
            self._last = now
            return Decision(
                True, float(timestamp), float(cost), 0.0, float(self._tokens)
            )

        target = now + (needed - tokens) / self._rate

        def admits(candidate: float) -> bool:
            return self._refilled(_exact_time(candidate, "timestamp")) >= needed

        retry = _nudged_retry(float(timestamp), target, admits)
        self._tokens = tokens
        self._last = now
        return Decision(False, float(timestamp), float(cost), retry, float(tokens))


class SlidingWindowCounter(_Limiter):
    """Sliding-window counter over two fixed windows of ``window_s`` seconds."""

    def __init__(
        self,
        window_s: Number,
        limit: int,
        start_s: Number = 0.0,
    ) -> None:
        self._window = _positive(window_s, "window_s")
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError(f"limit must be a positive integer, got {limit!r}")
        self._limit = limit
        super().__init__(start_s)
        self._index: int = math.floor(self._last / self._window)
        self._current: int = 0
        self._previous: int = 0

    def _view(self, exact_now: Fraction) -> tuple[int, Fraction, int, int]:
        """Return (window index, fraction into window, previous, current)."""
        ratio = exact_now / self._window
        index = math.floor(ratio)
        offset = ratio - index
        if index == self._index:
            return index, offset, self._previous, self._current
        if index == self._index + 1:
            return index, offset, self._current, 0
        return index, offset, 0, 0

    def _estimate(self, offset: Fraction, previous: int, current: int) -> Fraction:
        return previous * (1 - offset) + current

    def _earliest_admit(
        self, index: int, offset: Fraction, previous: int, current: int
    ) -> Fraction:
        """Exact earliest time at which a denied request would be admitted."""
        if current + 1 <= self._limit and previous > 0:
            slack = self._limit - 1 - current
            if slack < previous:
                share = 1 - Fraction(slack, previous)
                if share < 1:
                    return (index + share) * self._window
        # Next window: the current count becomes the previous count.
        share = Fraction(0)
        if current > self._limit - 1:
            share = 1 - Fraction(self._limit - 1, current)
        return (index + 1 + share) * self._window

    def try_acquire(self, timestamp: Number) -> Decision:
        """Admit or deny one request at ``timestamp``."""
        now = self._check_time(timestamp)
        index, offset, previous, current = self._view(now)
        estimate = self._estimate(offset, previous, current)
        if estimate + 1 <= self._limit:
            self._index, self._previous, self._current = index, previous, current + 1
            self._last = now
            remaining = max(0.0, float(self._limit - (estimate + 1)))
            return Decision(True, float(timestamp), 1.0, 0.0, remaining)

        target = self._earliest_admit(index, offset, previous, current)

        def admits(candidate: float) -> bool:
            cand_index, cand_offset, cand_prev, cand_cur = self._view(
                _exact_time(candidate, "timestamp")
            )
            return self._estimate(cand_offset, cand_prev, cand_cur) + 1 <= self._limit

        retry = _nudged_retry(float(timestamp), target, admits)
        self._index, self._previous, self._current = index, previous, current
        self._last = now
        remaining = max(0.0, float(self._limit - estimate))
        return Decision(False, float(timestamp), 1.0, retry, remaining)


def _normalise_trace(
    trace: Iterable[TraceItem], last: Fraction
) -> list[tuple[float, float]]:
    """Validate the whole trace before any limiter state changes."""
    items: list[tuple[float, float]] = []
    previous = last
    for item in trace:
        if isinstance(item, tuple):
            if len(item) != 2:
                raise ValueError(f"trace item must be (timestamp, cost): {item!r}")
            timestamp, cost = item
        else:
            timestamp, cost = item, 1.0
        exact = _exact_time(timestamp, "timestamp")
        _positive(cost, "cost")
        if exact < previous:
            raise ValueError(
                f"trace timestamps must be non-decreasing: {timestamp!r}"
            )
        previous = exact
        items.append((float(timestamp), float(cost)))
    return items


def simulate(
    limiter: TokenBucket | SlidingWindowCounter,
    trace: Iterable[TraceItem],
) -> SimulationResult:
    """Replay a trace through ``limiter`` and aggregate the decisions.

    Each trace item is either a timestamp (cost 1) or a ``(timestamp, cost)``
    pair.  Sliding-window counters ignore the cost, which is always 1 there.
    The whole trace is validated first; if any item is invalid nothing is
    applied to the limiter.
    """
    items = _normalise_trace(trace, limiter._last)
    decisions: list[Decision] = []
    for timestamp, cost in items:
        if isinstance(limiter, TokenBucket):
            decisions.append(limiter.try_acquire(timestamp, cost))
        else:
            decisions.append(limiter.try_acquire(timestamp))
    total = len(decisions)
    allowed = sum(1 for d in decisions if d.allowed)
    rejected = total - allowed
    return SimulationResult(
        decisions=tuple(decisions),
        requests=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=(rejected / total) if total else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
