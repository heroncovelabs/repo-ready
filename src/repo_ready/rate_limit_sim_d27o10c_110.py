"""Deterministic rate-limit simulators: token bucket and sliding-window counter.

Both limiters are driven by explicit float timestamps (seconds); no wall-clock
call is ever made, and only the standard library is used.

Precision model
---------------
Every float input (timestamp, rate, capacity, window) is interpreted as the
shortest decimal that represents it (``repr``), and all internal arithmetic is
done with :class:`fractions.Fraction`.  So ``0.1`` is exactly one tenth, and
ten refills of ``0.1`` add up to exactly one token.

``retry_after_s`` is returned as a float chosen so that a caller who retries at
``now + retry_after_s`` (plain float addition) is admitted.  It is never ``0.0``
for a denied request.

Token bucket
    Starts full (``capacity`` tokens) and refills continuously at
    ``rate_per_s`` tokens per second, capped at ``capacity``.  Each admitted
    request consumes one token.

Sliding-window counter
    Fixed windows of ``window_s`` seconds, aligned at multiples of
    ``window_s``.  The estimate at time ``t`` is
    ``previous_count * (1 - elapsed / window_s) + current_count`` where
    ``elapsed`` is the time since the start of the current window.  A request
    is admitted while ``estimate + 1 <= limit``.

Invalid parameters, non-finite or non-monotonic timestamps raise ``ValueError``
and leave the limiter state unchanged.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Iterable, Protocol, Sequence

__all__ = [
    "Decision",
    "SimulationResult",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate",
]

_RETRY_STEPS = 64


def _finite_float(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return result


def _positive(name: str, value: object) -> Fraction:
    result = _finite_float(name, value)
    if result <= 0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return Fraction(repr(result))


def _exact_time(name: str, value: object) -> Fraction:
    return Fraction(repr(_finite_float(name, value)))


def _retry_after(now: Fraction, now_float: float, target: Fraction) -> float:
    """Smallest float ``r`` (near the exact gap) with ``now_float + r`` at or after ``target``."""
    delta = float(target - now)
    retry = delta if delta > 0 else math.ulp(now_float)
    for _ in range(_RETRY_STEPS):
        if Fraction(repr(now_float + retry)) >= target:
            return retry
        retry += math.ulp(now_float + retry)
    raise RuntimeError("could not resolve retry_after_s precisely")


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``retry_after_s`` is ``0.0`` when allowed.  ``remaining`` is the tokens
    (token bucket) or admissions left in the window estimate (sliding window)
    after this decision, never negative.
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


class _Limiter(Protocol):
    def try_acquire(self, timestamp: float) -> Decision: ...


class TokenBucket:
    """Token bucket with continuous refill and explicit timestamps."""

    def __init__(
        self,
        rate_per_s: float,
        capacity: float,
        initial_tokens: float | None = None,
    ) -> None:
        self._rate = _positive("rate_per_s", rate_per_s)
        self._capacity = _positive("capacity", capacity)
        if self._capacity < 1:
            raise ValueError(f"capacity must be at least 1 token, got {capacity!r}")
        if initial_tokens is None:
            self._tokens = self._capacity
        else:
            start = _finite_float("initial_tokens", initial_tokens)
            if start < 0 or Fraction(repr(start)) > self._capacity:
                raise ValueError(
                    f"initial_tokens must be within [0, capacity], got {initial_tokens!r}"
                )
            self._tokens = Fraction(repr(start))
        self._last: Fraction | None = None

    @property
    def rate_per_s(self) -> float:
        return float(self._rate)

    @property
    def capacity(self) -> float:
        return float(self._capacity)

    def try_acquire(self, timestamp: float) -> Decision:
        now_float = _finite_float("timestamp", timestamp)
        now = Fraction(repr(now_float))
        if self._last is not None and now < self._last:
            raise ValueError(
                f"timestamps must be non-decreasing: {timestamp!r} < {float(self._last)!r}"
            )
        tokens = self._tokens
        if self._last is not None:
            tokens = min(self._capacity, tokens + (now - self._last) * self._rate)
        if tokens >= 1:
            tokens -= 1
            self._tokens = tokens
            self._last = now
            return Decision(now_float, True, 0.0, float(tokens))
        self._tokens = tokens
        self._last = now
        target = now + (1 - tokens) / self._rate
        retry = _retry_after(now, now_float, target)
        return Decision(now_float, False, retry, float(tokens))


class SlidingWindowCounter:
    """Sliding-window counter over two aligned fixed windows."""

    def __init__(self, limit: int, window_s: float) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError(f"limit must be an integer, got {limit!r}")
        if limit < 1:
            raise ValueError(f"limit must be at least 1, got {limit!r}")
        self._limit = limit
        self._window = _positive("window_s", window_s)
        self._index: int | None = None
        self._current = 0
        self._previous = 0
        self._last: Fraction | None = None

    @property
    def limit(self) -> int:
        return self._limit

    @property
    def window_s(self) -> float:
        return float(self._window)

    def _state_at(self, index: int) -> tuple[int, int]:
        """Return (previous, current) counts as seen from window ``index``."""
        if self._index is None:
            return 0, 0
        if index == self._index:
            return self._previous, self._current
        if index == self._index + 1:
            return self._current, 0
        return 0, 0

    def _estimate(self, now: Fraction, index: int, previous: int, current: int) -> Fraction:
        start = index * self._window
        share = 1 - (now - start) / self._window
        return previous * share + current

    def try_acquire(self, timestamp: float) -> Decision:
        now_float = _finite_float("timestamp", timestamp)
        now = Fraction(repr(now_float))
        if self._last is not None and now < self._last:
            raise ValueError(
                f"timestamps must be non-decreasing: {timestamp!r} < {float(self._last)!r}"
            )
        index = math.floor(now / self._window)
        previous, current = self._state_at(index)
        estimate = self._estimate(now, index, previous, current)
        if estimate + 1 <= self._limit:
            self._index, self._previous, self._current = index, previous, current + 1
            self._last = now
            remaining = max(Fraction(0), self._limit - (estimate + 1))
            return Decision(now_float, True, 0.0, float(remaining))

        target = self._next_allowed(now, index)
        self._index, self._previous, self._current = index, previous, current
        self._last = now
        remaining = max(Fraction(0), self._limit - estimate)
        retry = _retry_after(now, now_float, target)
        return Decision(now_float, False, retry, float(remaining))

    def _next_allowed(self, now: Fraction, index: int) -> Fraction:
        """Earliest exact time at or after ``now`` where a request is admitted."""
        for window in range(index, index + 3):
            previous, current = self._state_at(window)
            slack = self._limit - current - 1
            if slack < 0:
                continue
            start = window * self._window
            if previous <= slack:
                candidate = start
            else:
                share = Fraction(slack, previous)
                candidate = start + (1 - share) * self._window
            if candidate >= now:
                return candidate
        raise RuntimeError("no admission time found")  # pragma: no cover


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions plus aggregate rejection statistics."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float


def simulate(limiter: _Limiter, timestamps: Iterable[float]) -> SimulationResult:
    """Replay a bursty trace of request timestamps through ``limiter``.

    The trace must be finite and non-decreasing; otherwise ``ValueError`` is
    raised before any decision for the offending request is recorded.
    """
    checked: list[float] = []
    for raw in timestamps:
        checked.append(_finite_float("timestamp", raw))
    _check_monotonic(checked)
    decisions: list[Decision] = [limiter.try_acquire(ts) for ts in checked]
    allowed = sum(1 for d in decisions if d.allowed)
    total = len(decisions)
    rejected = total - allowed
    rate = rejected / total if total else 0.0
    return SimulationResult(tuple(decisions), total, allowed, rejected, rate)


def _check_monotonic(values: Sequence[float]) -> None:
    for prev, cur in zip(values, values[1:]):
        if cur < prev:
            raise ValueError(f"trace timestamps must be non-decreasing: {cur!r} < {prev!r}")
