"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven by explicit timestamps (seconds as
floats or ints).  Nothing reads the wall clock, and only the Python standard
library is used.

* :class:`TokenBucket` holds up to ``capacity`` tokens and refills continuously
  at ``rate_per_s`` tokens per second.  Each admitted request consumes one
  token, so bursts up to ``capacity`` are absorbed and the sustained admission
  rate is bounded by ``rate_per_s``.
* :class:`SlidingWindowCounter` keeps two fixed windows of ``window_s``
  seconds.  The estimate at time ``t`` is
  ``previous * (1 - elapsed_fraction) + current``, where ``previous`` and
  ``current`` are the admitted counts of the previous and current windows and
  ``elapsed_fraction`` is how far ``t`` has moved into the current window.  A
  request is admitted while ``estimate + 1 <= limit``.

Exactness
---------
Timestamps, rates, capacities and windows are converted to
:class:`fractions.Fraction` before any arithmetic.  A float is read through its
shortest decimal representation (``repr``), so ``0.1`` means one tenth and ten
refills of ``0.1`` tokens-per-token give exactly one whole token.  Ints are
exact.

Retry-after
-----------
A denied request gets ``retry_after_s``, the wait after which it is admitted.
The value is computed exactly, converted to a float, and then nudged upward by
the smallest float steps until replaying the request at ``now + retry_after_s``
(using the same float addition a caller would perform) is admitted.  A denied
request therefore never reports ``0.0``, and a retry at exactly
``now + retry_after_s`` succeeds.

Fail-closed validation
----------------------
Non-finite, non-numeric or boolean inputs, non-positive rates, capacities,
limits or windows, capacities below one token, out-of-range initial tokens,
and timestamps that go backwards all raise :class:`ValueError`.  Timestamps
are checked against the limiter's own state, and simulation traces are
validated in full before any request is processed.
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

_MAX_RETRY_NUDGE_STEPS = 100_000


def _exact(value: object, name: str) -> Fraction:
    """Return ``value`` as an exact Fraction, rejecting non-finite numbers."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite, got {value!r}")
        return Fraction(repr(value))
    return Fraction(value)


def _positive(value: object, name: str) -> Fraction:
    exact = _exact(value, name)
    if exact <= 0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return exact


def _timestamp(value: object, name: str = "timestamp") -> Fraction:
    return _exact(value, name)


def _retry_search(
    now_f: float,
    exact_target: Fraction,
    now_exact: Fraction,
    admitted_at: "object",
) -> float:
    """Return the smallest float wait ``r`` with ``admitted_at(now + r)``.

    ``exact_target`` is the exact earliest admission time (relative to
    ``now``).  Starting from its float rounding, the wait is increased by
    ``math.nextafter`` steps until the float addition ``now_f + r`` is
    admitted.  The result is always strictly positive.
    """
    wait = float(exact_target - now_exact)
    if wait <= 0.0:
        wait = 0.0
    for _ in range(_MAX_RETRY_NUDGE_STEPS):
        candidate = now_f + wait
        if admitted_at(_exact(candidate, "candidate")) and wait > 0.0:
            return wait
        # Step by the spacing of the sum grid: a finer step on ``wait`` can
        # leave ``now_f + wait`` unchanged when ``now_f`` is large.
        wait = wait + math.ulp(candidate)
    raise RuntimeError("could not compute an admissible retry_after_s")


@dataclass(frozen=True)
class Decision:
    """Outcome of one simulated request.

    ``remaining`` is the tokens left after the decision (token bucket) or the
    estimated requests still admissible in the current window (sliding
    window).  ``retry_after_s`` is ``0.0`` for admitted requests.
    """

    timestamp_s: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationReport:
    """Per-request decisions and aggregate rejection statistics."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


class TokenBucket:
    """Token bucket with continuous refill driven by explicit timestamps."""

    def __init__(
        self,
        rate_per_s: float,
        capacity: float,
        *,
        initial_tokens: float | None = None,
        start_time_s: float = 0.0,
    ) -> None:
        self._rate = _positive(rate_per_s, "rate_per_s")
        self._capacity = _positive(capacity, "capacity")
        if self._capacity < 1:
            raise ValueError(f"capacity must be at least 1 token, got {capacity!r}")
        if initial_tokens is None:
            tokens = self._capacity
        else:
            tokens = _exact(initial_tokens, "initial_tokens")
            if tokens < 0 or tokens > self._capacity:
                raise ValueError(
                    f"initial_tokens must be within [0, capacity], got {initial_tokens!r}"
                )
        self._tokens = tokens
        self._last = _timestamp(start_time_s, "start_time_s")

    @property
    def rate_per_s(self) -> float:
        return float(self._rate)

    @property
    def capacity(self) -> float:
        return float(self._capacity)

    def _tokens_at(self, tokens: Fraction, last: Fraction, when: Fraction) -> Fraction:
        return min(self._capacity, tokens + self._rate * (when - last))

    def try_acquire(self, now_s: float) -> Decision:
        """Refill to ``now_s`` and try to take one token."""
        now = _timestamp(now_s, "now_s")
        if now < self._last:
            raise ValueError(
                f"timestamps must be non-decreasing: {now_s!r} is before the last"
                " processed time"
            )
        self._tokens = self._tokens_at(self._tokens, self._last, now)
        self._last = now

        if self._tokens >= 1:
            self._tokens -= 1
            return Decision(float(now_s), True, 0.0, float(self._tokens))

        tokens_now, last_now = self._tokens, now

        def admitted_at(when: Fraction) -> bool:
            return self._tokens_at(tokens_now, last_now, when) >= 1

        exact_target = now + (1 - tokens_now) / self._rate
        wait = _retry_search(float(now_s), exact_target, now, admitted_at)
        return Decision(float(now_s), False, wait, float(self._tokens))


class SlidingWindowCounter:
    """Two-fixed-window sliding counter with explicit timestamps."""

    def __init__(
        self,
        limit: int,
        window_s: float,
        *,
        start_time_s: float = 0.0,
    ) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError(f"limit must be an int, got {limit!r}")
        if limit < 1:
            raise ValueError(f"limit must be positive, got {limit!r}")
        self._limit = limit
        self._window = _positive(window_s, "window_s")
        self._last = _timestamp(start_time_s, "start_time_s")
        self._index = self._window_index(self._last)
        self._prev = 0
        self._cur = 0

    @property
    def limit(self) -> int:
        return self._limit

    @property
    def window_s(self) -> float:
        return float(self._window)

    def _window_index(self, when: Fraction) -> int:
        return math.floor(when / self._window)

    def _estimate(self, index: int, prev: int, cur: int, when: Fraction) -> Fraction:
        """Estimate at ``when`` from window state ``(index, prev, cur)``."""
        target = self._window_index(when)
        if target == index:
            prev_now, cur_now = prev, cur
        elif target == index + 1:
            prev_now, cur_now = cur, 0
        else:
            prev_now, cur_now = 0, 0
        start = target * self._window
        fraction = (when - start) / self._window
        return prev_now * (1 - fraction) + cur_now

    def _roll(self, when: Fraction) -> None:
        target = self._window_index(when)
        if target == self._index:
            return
        if target == self._index + 1:
            self._prev, self._cur = self._cur, 0
        else:
            self._prev, self._cur = 0, 0
        self._index = target

    def try_acquire(self, now_s: float) -> Decision:
        """Admit or deny one request at ``now_s``."""
        now = _timestamp(now_s, "now_s")
        if now < self._last:
            raise ValueError(
                f"timestamps must be non-decreasing: {now_s!r} is before the last"
                " processed time"
            )
        self._roll(now)
        self._last = now

        estimate = self._estimate(self._index, self._prev, self._cur, now)
        if estimate + 1 <= self._limit:
            self._cur += 1
            estimate += 1
            return Decision(
                float(now_s), True, 0.0, float(self._limit - estimate)
            )

        index, prev, cur = self._index, self._prev, self._cur
        exact_target = self._earliest_admission(index, prev, cur, now)

        def admitted_at(when: Fraction) -> bool:
            return self._estimate(index, prev, cur, when) + 1 <= self._limit

        wait = _retry_search(float(now_s), exact_target, now, admitted_at)
        remaining = max(Fraction(0), self._limit - estimate)
        return Decision(float(now_s), False, wait, float(remaining))

    def _earliest_admission(
        self, index: int, prev: int, cur: int, now: Fraction
    ) -> Fraction:
        """Earliest exact time at or after ``now`` where a request is admitted."""
        window = self._window
        fraction = _first_admissible_fraction(prev, cur, self._limit)
        if fraction is not None:
            return max(now, (index + fraction) * window)
        fraction = _first_admissible_fraction(cur, 0, self._limit)
        if fraction is not None:
            return max(now, (index + 1 + fraction) * window)
        return max(now, (index + 2) * window)


def _first_admissible_fraction(prev: int, cur: int, limit: int) -> Fraction | None:
    """Smallest ``f`` in ``[0, 1)`` with ``prev * (1 - f) + cur + 1 <= limit``.

    Returns ``None`` when no point in the window admits a request.
    """
    slack = limit - cur - 1
    if slack < 0:
        return None
    if prev <= slack:
        return Fraction(0)
    fraction = 1 - Fraction(slack, prev)
    return fraction if fraction < 1 else None


Limiter = Union[TokenBucket, SlidingWindowCounter]


def simulate(limiter: Limiter, timestamps: Iterable[float]) -> SimulationReport:
    """Replay a bursty trace of request timestamps through ``limiter``.

    The whole trace is validated (finite, non-decreasing) before the first
    request is processed.  Returns per-request decisions and aggregate
    rejection statistics.
    """
    trace = list(timestamps)
    previous: Fraction | None = None
    for position, stamp in enumerate(trace):
        exact = _timestamp(stamp, f"timestamps[{position}]")
        if previous is not None and exact < previous:
            raise ValueError(
                f"trace timestamps must be non-decreasing at index {position}"
            )
        previous = exact

    decisions = tuple(limiter.try_acquire(stamp) for stamp in trace)
    allowed = sum(1 for decision in decisions if decision.allowed)
    total = len(decisions)
    rejected = total - allowed
    rejection_rate = rejected / total if total else 0.0
    max_retry = max((d.retry_after_s for d in decisions if not d.allowed), default=0.0)
    return SimulationReport(
        decisions=decisions,
        total=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejection_rate,
        max_retry_after_s=max_retry,
    )
