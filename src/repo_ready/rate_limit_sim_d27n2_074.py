"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven by explicit float timestamps (seconds);
no wall-clock calls are made and only the standard library is used:

* ``TokenBucket(rate, capacity, ...)`` refills ``rate`` tokens per second up to
  ``capacity``.  A request costing ``cost`` tokens is admitted when that many
  tokens are available.
* ``SlidingWindowCounter(limit, window_s, ...)`` keeps two fixed windows.  The
  estimated load is ``previous * (1 - elapsed_fraction) + current``, where
  ``previous`` and ``current`` are the admitted counts of the previous and the
  current window.

All arithmetic is exact.  Each float input is read as its 15-significant-digit
decimal value, so ``0.3`` is exactly ``3/10`` and ten refills of ``0.1`` add up
to exactly one token.  A denied request's
``retry_after_s`` is the smallest float such that a caller who retries at
``now + retry_after_s`` (in float arithmetic) is admitted; it is never ``0.0``.

``simulate`` runs a trace of non-decreasing timestamps through a limiter and
returns per-request decisions plus aggregate rejection statistics.  Invalid
parameters and non-monotonic or non-finite timestamps raise ``ValueError``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction
from typing import Protocol


@dataclass(frozen=True)
class Decision:
    """Outcome of one request against a limiter."""

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationStats:
    """Aggregate statistics over a simulated trace."""

    total: int
    allowed: int
    denied: int
    rejection_rate: float
    max_retry_after_s: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions and aggregate statistics for a trace."""

    decisions: tuple[Decision, ...]
    stats: SimulationStats


class Limiter(Protocol):
    def try_acquire(self, now: float, cost: float = 1) -> Decision: ...


def _check_finite(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def _check_positive(name: str, value: object) -> float:
    value = _check_finite(name, value)
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def _exact(value: float | int) -> Fraction:
    """Exact rational for a number, quantized to 15 significant digits.

    Floats carry about 15 reliable decimal digits; rounding to that precision
    removes accumulation noise such as ``0.1 * 10 == 0.9999999999999999``.
    """
    if isinstance(value, int):
        return Fraction(value)
    return Fraction(f"{float(value):.15g}")


def _retry_after(now_f: float, ready: Fraction) -> float:
    """Smallest float ``ra`` (>0) with ``exact(now_f + ra) >= ready``.

    ``now_f`` is the caller's float timestamp and ``ready`` the exact instant
    at which the request becomes admissible.  The check mirrors what a caller
    computes when retrying at ``now + ra`` in float arithmetic.
    """
    target = float(ready)
    while _exact(target) < ready:
        target = math.nextafter(target, math.inf)
    ra = target - now_f
    if ra <= 0:
        ra = math.nextafter(0.0, math.inf)
    while _exact(now_f + ra) < ready:
        ra = math.nextafter(ra, math.inf)
    return ra


class TokenBucket:
    """Token bucket refilled at ``rate`` tokens/s, holding at most ``capacity``.

    The bucket starts at ``start_time`` with ``initial_tokens`` (default: full).
    """

    def __init__(
        self,
        rate: float,
        capacity: float,
        *,
        initial_tokens: float | None = None,
        start_time: float = 0.0,
    ) -> None:
        self._rate = _exact(_check_positive("rate", rate))
        self._capacity = _exact(_check_positive("capacity", capacity))
        start = _check_finite("start_time", start_time)
        if initial_tokens is None:
            tokens = self._capacity
        else:
            tokens = _exact(_check_finite("initial_tokens", initial_tokens))
            if tokens < 0 or tokens > self._capacity:
                raise ValueError("initial_tokens must be within [0, capacity]")
        self._tokens = tokens
        self._last = _exact(start)
        self._last_float = start

    def _refill(self, now: float) -> None:
        if now < self._last_float:
            raise ValueError("timestamps must be monotonic non-decreasing")
        exact_now = _exact(now)
        self._tokens = min(
            self._capacity,
            self._tokens + (exact_now - self._last) * self._rate,
        )
        self._last = exact_now
        self._last_float = now

    def try_acquire(self, now: float, cost: float = 1) -> Decision:
        now = _check_finite("now", now)
        cost_exact = _exact(_check_positive("cost", cost))
        if cost_exact > self._capacity:
            raise ValueError("cost must not exceed capacity")
        self._refill(now)
        if self._tokens >= cost_exact:
            self._tokens -= cost_exact
            return Decision(now, True, 0.0, float(self._tokens))
        ready = self._last + (cost_exact - self._tokens) / self._rate
        retry = _retry_after(now, ready)
        return Decision(now, False, retry, float(self._tokens))

    def tokens_at(self, now: float) -> float:
        """Tokens available at ``now`` (advances the bucket to ``now``)."""
        self._refill(_check_finite("now", now))
        return float(self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter with fixed windows of ``window_s`` seconds.

    Windows are aligned to ``start_time``.  A request is admitted when
    ``previous * (1 - elapsed) + current + cost <= limit``, where ``elapsed``
    is the fraction of the current window that has passed.
    """

    def __init__(
        self,
        limit: int,
        window_s: float,
        *,
        start_time: float = 0.0,
    ) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("limit must be a positive integer")
        self._limit = limit
        self._window = _exact(_check_positive("window_s", window_s))
        self._start_float = _check_finite("start_time", start_time)
        self._start = _exact(self._start_float)
        self._last_float = self._start_float
        self._index = 0  # index of the window holding the latest admitted state
        self._curr = 0  # admitted count in window ``_index``
        self._prev = 0  # admitted count in window ``_index - 1``

    def _window_start(self, index: int) -> Fraction:
        return self._start + index * self._window

    def _estimate(self, prev: int, curr: int, index: int, t: Fraction) -> Fraction:
        elapsed = (t - self._window_start(index)) / self._window
        return prev * (1 - elapsed) + curr

    def _earliest_in_window(
        self, prev: int, curr: int, index: int, cost: int, now: Fraction
    ) -> Fraction | None:
        """Earliest time in window ``index`` (>= now) where cost is admitted."""
        slack = self._limit - cost - curr
        if slack < 0:
            return None
        ws = self._window_start(index)
        if prev == 0:
            needed = ws
        else:
            elapsed_needed = 1 - Fraction(slack, prev)
            needed = ws + elapsed_needed * self._window
        t = max(now, needed)
        if t < ws + self._window:
            return t
        return None

    def try_acquire(self, now: float, cost: float = 1) -> Decision:
        now_f = _check_finite("now", now)
        if isinstance(cost, bool) or not isinstance(cost, int) or cost < 1:
            raise ValueError("cost must be a positive integer")
        if cost > self._limit:
            raise ValueError("cost must not exceed limit")
        if now_f < self._last_float:
            raise ValueError("timestamps must be monotonic non-decreasing")
        self._last_float = now_f
        now_x = _exact(now_f)

        index = (now_x - self._start) // self._window
        if index == self._index + 1:
            self._prev, self._curr = self._curr, 0
        elif index > self._index + 1:
            self._prev, self._curr = 0, 0
        self._index = index

        estimate = self._estimate(self._prev, self._curr, index, now_x)
        if estimate + cost <= self._limit:
            self._curr += cost
            remaining = self._limit - self._estimate(
                self._prev, self._curr, index, now_x
            )
            return Decision(now_f, True, 0.0, float(max(remaining, Fraction(0))))

        ready = self._earliest_in_window(self._prev, self._curr, index, cost, now_x)
        if ready is None:
            ready = self._earliest_in_window(
                self._curr, 0, index + 1, cost, now_x
            )
        if ready is None:
            ready = self._window_start(index + 2)
        retry = _retry_after(now_f, ready)
        remaining = max(self._limit - estimate, Fraction(0))
        return Decision(now_f, False, retry, float(remaining))


def simulate(limiter: Limiter, timestamps: Iterable[float]) -> SimulationResult:
    """Run one request per timestamp (cost 1) through ``limiter``.

    Timestamps must be finite and non-decreasing; violations raise ``ValueError``.
    """
    decisions: list[Decision] = []
    for ts in timestamps:
        decisions.append(limiter.try_acquire(ts))
    total = len(decisions)
    denied = sum(1 for d in decisions if not d.allowed)
    allowed = total - denied
    stats = SimulationStats(
        total=total,
        allowed=allowed,
        denied=denied,
        rejection_rate=(denied / total) if total else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
    return SimulationResult(tuple(decisions), stats)
