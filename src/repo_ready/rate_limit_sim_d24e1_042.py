"""Deterministic rate-limit simulators for API quotas.

Two limiters are driven only by the timestamps (seconds) passed to them; no
clock is ever read.

* :class:`TokenBucket` starts full, refills continuously at ``refill_rate``
  tokens per second up to ``capacity`` and spends one token per admitted
  request.
* :class:`SlidingWindowCounter` uses fixed windows ``[k * window_s,
  (k + 1) * window_s)`` aligned to timestamp zero and estimates usage as
  ``previous * (1 - elapsed / window_s) + current``.  A request is admitted
  when the estimate plus one does not exceed ``limit``.

Rejected requests consume no quota.

Precision
---------
Each number is read as the shortest decimal that round-trips to its float (so
``0.1`` means exactly one tenth) and all state is exact rational arithmetic, so
refills never drift.  ``retry_after_s`` is the exact wait until a request would
be admitted if no other request is admitted first, rounded up to a float.
Adding it to a large timestamp in float arithmetic may itself round.  It is
``0.0`` for admitted requests and ``math.inf`` when ``capacity`` or ``limit``
is below one (no request can ever be admitted) or the wait exceeds the float
range.

Deliberate limits
-----------------
* Every request costs exactly one token; weighted requests are not modelled.
* Numbers must be ``int`` or ``float`` (not ``bool``) and are converted to
  ``float``.  Timestamps may be negative but must be finite and non-decreasing.
* Traces must be non-empty sequences.
* :class:`Decision`, :class:`RateLimitStats` and :class:`SimulationResult` are
  output records built by this module and do not validate their fields.

Wrong types raise ``TypeError``; invalid values raise ``ValueError``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

__all__ = [
    "Decision",
    "RateLimitStats",
    "SimulationResult",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate",
]


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``remaining`` is the quota, in tokens, left after this decision.  It may be
    fractional.
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class RateLimitStats:
    """Aggregate results of one simulated trace."""

    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions, in trace order, and their aggregate stats."""

    decisions: tuple[Decision, ...]
    stats: RateLimitStats


def _finite(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be an int or float, got {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError:
        raise ValueError(f"{name} is outside the float range") from None
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _positive(name: str, value: object) -> float:
    number = _finite(name, value)
    if number <= 0:
        raise ValueError(f"{name} must be positive")
    return number


def _exact(value: float) -> Fraction:
    return Fraction(repr(value))


def _round_up(value: Fraction) -> float:
    try:
        number = float(value)
    except OverflowError:
        return math.inf
    if _exact(number) < value:
        return math.nextafter(number, math.inf)
    return number


class _Limiter:
    """Shared timestamp validation for the limiters."""

    def __init__(self) -> None:
        self._last: float | None = None

    def _check_time(self, name: str, value: object, previous: float | None) -> float:
        number = _finite(name, value)
        if previous is not None and number < previous:
            raise ValueError(f"{name} {number!r} is earlier than {previous!r}")
        return number

    def allow(self, timestamp: float) -> Decision:
        """Decide the request arriving at ``timestamp`` and update state.

        Raises ``TypeError`` if ``timestamp`` is not an int or float, and
        ``ValueError`` if it is not finite or precedes the previous request.
        State is unchanged when an error is raised.
        """
        number = self._check_time("timestamp", timestamp, self._last)
        decision = self._decide(number)
        self._last = number
        return decision

    def _decide(self, timestamp: float) -> Decision:
        raise NotImplementedError


class TokenBucket(_Limiter):
    """Token-bucket limiter that starts full."""

    def __init__(self, capacity: float, refill_rate: float) -> None:
        """Create a bucket of ``capacity`` tokens refilled per second.

        Raises ``TypeError`` for non-numbers and ``ValueError`` unless both
        arguments are finite and positive.
        """
        super().__init__()
        self._capacity = _exact(_positive("capacity", capacity))
        self._rate = _exact(_positive("refill_rate", refill_rate))
        self._tokens = self._capacity

    def _decide(self, timestamp: float) -> Decision:
        if self._last is not None:
            elapsed = _exact(timestamp) - _exact(self._last)
            self._tokens = min(self._capacity, self._tokens + elapsed * self._rate)
        allowed = self._tokens >= 1
        retry_after = 0.0
        if allowed:
            self._tokens -= 1
        elif self._capacity < 1:
            retry_after = math.inf
        else:
            retry_after = _round_up((1 - self._tokens) / self._rate)
        return Decision(timestamp, allowed, retry_after, float(self._tokens))


class SlidingWindowCounter(_Limiter):
    """Sliding-window-counter limiter (weighted previous fixed window)."""

    def __init__(self, limit: float, window_s: float) -> None:
        """Allow about ``limit`` requests per ``window_s`` seconds.

        Raises ``TypeError`` for non-numbers and ``ValueError`` unless both
        arguments are finite and positive.
        """
        super().__init__()
        self._limit = _exact(_positive("limit", limit))
        self._window = _exact(_positive("window_s", window_s))
        self._index: int | None = None
        self._previous = 0
        self._current = 0

    def _decide(self, timestamp: float) -> Decision:
        now = _exact(timestamp)
        index = now // self._window
        if index != self._index:
            adjacent = self._index is not None and index == self._index + 1
            self._previous = self._current if adjacent else 0
            self._current = 0
            self._index = index
        elapsed = now - index * self._window
        estimate = self._previous * (1 - elapsed / self._window) + self._current
        allowed = estimate + 1 <= self._limit
        retry_after = 0.0
        if allowed:
            self._current += 1
            estimate += 1
        elif self._limit < 1:
            retry_after = math.inf
        else:
            retry_after = _round_up(self._admission_time(index) - now)
        return Decision(timestamp, allowed, retry_after, float(self._limit - estimate))

    def _admission_time(self, index: int) -> Fraction:
        """Return when a rejected request would fit; requires ``limit >= 1``."""
        headroom = self._limit - 1
        if self._current <= headroom:
            # The previous window's weight decays enough within this window.
            start = index * self._window
            weighted, spare = self._previous, headroom - self._current
        else:
            # The current count must itself decay during the next window.
            start = (index + 1) * self._window
            weighted, spare = self._current, headroom
        return start + self._window * (1 - spare / weighted)


def simulate(
    limiter: TokenBucket | SlidingWindowCounter, timestamps: Sequence[float]
) -> SimulationResult:
    """Run a request trace through ``limiter`` and summarize the decisions.

    The limiter keeps its state, so a trace continues from earlier requests.
    The whole trace is validated before any request is applied.

    Raises ``TypeError`` if ``limiter`` is not one of the two limiters, if
    ``timestamps`` is not a list-like sequence or if an item is not an int or
    float.  Raises ``ValueError`` if the trace is empty, has a non-finite item,
    decreases, or starts before the limiter's previous request.
    """
    if not isinstance(limiter, (TokenBucket, SlidingWindowCounter)):
        raise TypeError(
            "limiter must be a TokenBucket or SlidingWindowCounter, "
            f"got {type(limiter).__name__}"
        )
    if isinstance(timestamps, (str, bytes, bytearray)) or not isinstance(
        timestamps, Sequence
    ):
        raise TypeError(f"timestamps must be a sequence, got {type(timestamps).__name__}")
    if not timestamps:
        raise ValueError("timestamps must not be empty")
    trace: list[float] = []
    previous = limiter._last
    for position, value in enumerate(timestamps):
        previous = limiter._check_time(f"timestamps[{position}]", value, previous)
        trace.append(previous)
    decisions = tuple(limiter.allow(value) for value in trace)
    rejected = sum(not item.allowed for item in decisions)
    stats = RateLimitStats(
        total=len(decisions),
        allowed=len(decisions) - rejected,
        rejected=rejected,
        rejection_rate=rejected / len(decisions),
        max_retry_after_s=max(item.retry_after_s for item in decisions),
    )
    return SimulationResult(decisions, stats)
