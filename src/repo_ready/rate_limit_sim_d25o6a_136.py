"""Deterministic rate-limit simulators: token bucket and sliding-window counter.

Both limiters are driven by explicit float timestamps (seconds); they never
read the wall clock and use only the standard library.

Arithmetic is exact: each float input is converted through its shortest
decimal representation (``repr``), so ``0.1`` means exactly one tenth and ten
refills of ``0.1`` add up to exactly one token.  Retry-after values are
rounded *up* to the next float, so a caller that retries at
``t + retry_after_s`` is admitted.  A small time tolerance (a few ulps of the
current timestamp) absorbs the rounding that the caller's own float addition
introduces at large timestamps.

Invalid parameters and non-monotonic timestamps raise :class:`ValueError`
(fail-closed); nothing is silently clamped or admitted.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction
from typing import Union

__all__ = [
    "Decision",
    "SimulationReport",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate",
]

Number = Union[int, float]
TraceItem = Union[Number, tuple[Number, Number]]


# ---------------------------------------------------------------------------
# Validation and exact-arithmetic helpers
# ---------------------------------------------------------------------------


def _finite(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number, got {type(value).__name__}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _positive(name: str, value: object) -> float:
    result = _finite(name, value)
    if result <= 0.0:
        raise ValueError(f"{name} must be positive")
    return result


def _exact(value: float) -> Fraction:
    """Exact rational for the shortest decimal representation of a float."""
    return Fraction(repr(value))


def _time_tolerance(timestamp: float) -> Fraction:
    """Slack (seconds) absorbing float rounding of ``t + retry_after_s``."""
    return _exact(4.0 * math.ulp(max(1.0, abs(timestamp))))


def _ceil_float(value: Fraction) -> float:
    """Smallest float that is >= ``value``."""
    result = float(value)
    if Fraction(result) < value:
        result = math.nextafter(result, math.inf)
    return result


def _check_timestamp(timestamp: object, last: Fraction | None) -> tuple[float, Fraction]:
    ts = _finite("timestamp", timestamp)
    exact = _exact(ts)
    if last is not None and exact < last:
        raise ValueError("timestamps must be monotonic (non-decreasing)")
    return ts, exact


def _check_cost(cost: object) -> float:
    return _positive("cost", cost)


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``retry_after_s`` is 0.0 when allowed; when denied it is strictly positive
    and a request issued at ``timestamp + retry_after_s`` is admitted.
    ``remaining`` is the allowance left after this decision (tokens for a
    token bucket, admissions for a sliding window), never negative.
    """

    timestamp: float
    cost: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationReport:
    decisions: tuple[Decision, ...]
    requests: int
    allowed: int
    denied: int
    rejection_rate: float
    max_retry_after_s: float


# ---------------------------------------------------------------------------
# Token bucket
# ---------------------------------------------------------------------------


class TokenBucket:
    """Token bucket refilled continuously at ``rate`` tokens per second.

    The bucket starts full (``initial_tokens`` defaults to ``capacity``),
    so a burst of up to ``capacity`` requests is absorbed immediately.
    """

    def __init__(
        self,
        rate: Number,
        capacity: Number,
        initial_tokens: Number | None = None,
        start_s: Number = 0.0,
    ) -> None:
        self._rate_f = _positive("rate", rate)
        self._capacity_f = _positive("capacity", capacity)
        self._rate = _exact(self._rate_f)
        self._capacity = _exact(self._capacity_f)
        if initial_tokens is None:
            tokens_f = self._capacity_f
        else:
            tokens_f = _finite("initial_tokens", initial_tokens)
            if tokens_f < 0.0 or tokens_f > self._capacity_f:
                raise ValueError("initial_tokens must be within [0, capacity]")
        self._tokens = _exact(tokens_f)
        # The refill clock starts at ``start_s`` so an empty bucket accrues
        # tokens for the time between creation and its first request.
        self._start = _exact(_finite("start_s", start_s))
        self._last: Fraction | None = self._start

    @property
    def rate(self) -> float:
        return self._rate_f

    @property
    def capacity(self) -> float:
        return self._capacity_f

    def request(self, timestamp: Number, cost: Number = 1.0) -> Decision:
        cost_f = _check_cost(cost)
        cost_x = _exact(cost_f)
        if cost_x > self._capacity:
            raise ValueError("cost exceeds bucket capacity and can never be admitted")
        ts, now = _check_timestamp(timestamp, self._last)

        # Refill from the previous request (state is only mutated after validation).
        tokens = min(self._capacity, self._tokens + (now - self._last) * self._rate)
        tol = _time_tolerance(ts)

        if tokens + tol * self._rate >= cost_x:
            tokens = max(Fraction(0), tokens - cost_x)
            self._tokens, self._last = tokens, now
            return Decision(ts, cost_f, True, 0.0, float(tokens))

        self._tokens, self._last = tokens, now
        wait = (cost_x - tokens) / self._rate
        retry = max(_ceil_float(wait), math.nextafter(0.0, math.inf))
        return Decision(ts, cost_f, False, retry, float(tokens))


# ---------------------------------------------------------------------------
# Sliding-window counter
# ---------------------------------------------------------------------------


class SlidingWindowCounter:
    """Sliding-window counter over two fixed windows.

    The estimate at time ``t`` is
    ``previous_count * overlap + current_count`` where ``overlap`` is the
    fraction of the previous fixed window that still lies within the last
    ``window_s`` seconds.  At most ``limit`` admissions are allowed per estimate.
    """

    def __init__(self, limit: int, window_s: Number) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError("limit must be an integer")
        if limit <= 0:
            raise ValueError("limit must be positive")
        self._limit = limit
        self._window_f = _positive("window_s", window_s)
        self._window = _exact(self._window_f)
        self._index: int | None = None
        self._prev = 0
        self._cur = 0
        self._last: Fraction | None = None

    @property
    def limit(self) -> int:
        return self._limit

    @property
    def window_s(self) -> float:
        return self._window_f

    def _window_index(self, now: Fraction, tol: Fraction) -> int:
        q = now / self._window
        idx = math.floor(q)
        # Snap to the next window when the timestamp is within tolerance of it.
        if (idx + 1 - q) * self._window <= tol:
            idx += 1
        return idx

    def _estimate(self, now: Fraction, index: int, prev: int, cur: int) -> Fraction:
        start = index * self._window
        overlap = 1 - (now - start) / self._window
        return prev * overlap + cur

    def request(self, timestamp: Number, cost: Number = 1.0) -> Decision:
        # Each request counts one admission; ``cost`` must be 1 for a count window.
        if _finite("cost", cost) != 1.0:
            raise ValueError("sliding-window counter admits one unit per request (cost=1)")
        ts, now = _check_timestamp(timestamp, self._last)
        tol = _time_tolerance(ts)
        idx = self._window_index(now, tol)

        prev, cur = self._prev, self._cur
        if self._index is None or idx > self._index + 1:
            prev, cur = 0, 0
        elif idx == self._index + 1:
            prev, cur = self._cur, 0
        # Same window: keep counts.

        start = idx * self._window
        slope = Fraction(prev) / self._window
        est = self._estimate(now, idx, prev, cur)
        eps = slope * tol  # count slack corresponding to the time tolerance
        limit = self._limit

        if est + 1 <= limit + eps:
            cur += 1
            allowed = True
            retry = 0.0
        else:
            allowed = False
            retry = self._retry_after(now, start, prev, cur, limit)
        est_after = self._estimate(now, idx, prev, cur)

        self._index, self._prev, self._cur, self._last = idx, prev, cur, now
        remaining = max(0.0, float(limit - est_after))
        return Decision(ts, 1.0, allowed, retry, remaining)

    def _retry_after(self, now: Fraction, start: Fraction, prev: int, cur: int, limit: int) -> float:
        w = self._window
        end = start + w
        target: Fraction | None = None
        if cur <= limit - 1 and prev > 0:
            t_a = start + w * (1 - Fraction(limit - 1 - cur, prev))
            if t_a < end:
                target = t_a
        if target is None:
            if cur <= limit - 1:
                target = end  # previous count rolls off at the window boundary
            else:
                # Next window: the old count decays linearly from ``cur``.
                target = end + w * (1 - Fraction(limit - 1, cur))
        wait = target - now
        return max(_ceil_float(wait), math.nextafter(0.0, math.inf))


# ---------------------------------------------------------------------------
# Trace simulation
# ---------------------------------------------------------------------------


def _normalise_trace(trace: Iterable[TraceItem]) -> list[tuple[float, float]]:
    items: list[tuple[float, float]] = []
    last: Fraction | None = None
    for item in trace:
        if isinstance(item, tuple):
            if len(item) != 2:
                raise ValueError("trace items must be timestamps or (timestamp, cost) pairs")
            raw_ts, raw_cost = item
        else:
            raw_ts, raw_cost = item, 1.0
        ts, exact = _check_timestamp(raw_ts, last)
        items.append((ts, _check_cost(raw_cost)))
        last = exact
    return items


def simulate(
    limiter: TokenBucket | SlidingWindowCounter,
    trace: Iterable[TraceItem],
) -> SimulationReport:
    """Replay a request trace through ``limiter`` and aggregate the outcome.

    ``trace`` items are float timestamps or ``(timestamp, cost)`` pairs.  The
    whole trace is validated (monotonic timestamps, positive costs) before any
    request is applied to the limiter.
    """
    if not isinstance(limiter, (TokenBucket, SlidingWindowCounter)):
        raise ValueError("limiter must be a TokenBucket or SlidingWindowCounter")
    items = _normalise_trace(trace)
    decisions = tuple(limiter.request(ts, cost) for ts, cost in items)
    total = len(decisions)
    denied = sum(1 for d in decisions if not d.allowed)
    return SimulationReport(
        decisions=decisions,
        requests=total,
        allowed=total - denied,
        denied=denied,
        rejection_rate=(denied / total) if total else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
