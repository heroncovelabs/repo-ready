"""Deterministic, unit-cost API quota simulation.

Timestamps are explicit seconds and may repeat. Requests at the same timestamp
are processed in input order. Decisions report the quota left after processing
the request and the delay until a unit request could pass if no other requests
arrive first.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction
from math import inf, isfinite
from typing import Protocol

@dataclass(frozen=True)
class Decision:
    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining_tokens: float

@dataclass(frozen=True)
class SimulationResult:
    decisions: tuple[Decision, ...]
    rejected: int

    @property
    def total(self) -> int:
        return len(self.decisions)

    @property
    def allowed(self) -> int:
        return self.total - self.rejected

    @property
    def rejection_rate(self) -> float:
        return self.rejected / self.total if self.total else 0.0

def _finite_number(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not isfinite(number):
        raise ValueError(f"{name} must be a finite number")
    return number

def _positive_number(value: float, name: str) -> Fraction:
    number = _finite_number(value, name)
    if number <= 0:
        raise ValueError(f"{name} must be positive")
    return Fraction(value) if isinstance(value, int) else Fraction(str(number))

def _check_order(timestamp: float, previous: float | None) -> None:
    if previous is not None and timestamp < previous:
        raise ValueError("timestamps must be nondecreasing")

def _delay_as_float(delay: Fraction) -> float:
    try:
        return float(delay)
    except OverflowError:
        return inf

class TokenBucket:
    """An initially full bucket with a continuous refill rate in tokens/sec."""

    def __init__(self, capacity: float, refill_rate: float) -> None:
        self._capacity = _positive_number(capacity, "capacity")
        self._refill_rate = _positive_number(refill_rate, "refill_rate")
        self._tokens = self._capacity
        self._last_timestamp: float | None = None

    def allow(self, timestamp: float) -> Decision:
        """Process one request. A denied request does not spend tokens."""
        timestamp = _finite_number(timestamp, "timestamp")
        previous = self._last_timestamp
        _check_order(timestamp, previous)

        if previous is not None:
            # Use the decimal spellings of input floats to avoid accumulated
            # rounding error and spurious denials at decimal trace boundaries.
            elapsed = Fraction(str(timestamp)) - Fraction(str(previous))
            self._tokens = min(
                self._capacity, self._tokens + elapsed * self._refill_rate
            )
        self._last_timestamp = timestamp

        if self._tokens >= 1:
            self._tokens -= 1
            return Decision(timestamp, True, 0.0, float(self._tokens))

        # A positive capacity smaller than one can never serve a unit request.
        retry = (
            inf
            if self._capacity < 1
            else _delay_as_float((1 - self._tokens) / self._refill_rate)
        )
        return Decision(timestamp, False, retry, float(self._tokens))

class SlidingWindowCounter:
    """Estimate a rolling count using two adjacent, zero-aligned windows.

    The estimate is the current window's accepted count plus the previous
    window's accepted count weighted by the fraction of that window still
    overlapping the rolling window. A request passes only if adding it would
    keep the estimate at or below the positive integer limit.
    """

    def __init__(self, limit: int, window_s: float) -> None:
        quota = _positive_number(limit, "limit")
        if quota.denominator != 1:
            raise ValueError("limit must be an integer")
        self._limit = int(quota)
        self._window_s = _positive_number(window_s, "window_s")
        self._last_timestamp: float | None = None
        self._window_index: int | None = None
        self._current = 0
        self._previous = 0

    def allow(self, timestamp: float) -> Decision:
        """Process one request using the weighted count at timestamp."""
        timestamp = _finite_number(timestamp, "timestamp")
        _check_order(timestamp, self._last_timestamp)

        index, offset = divmod(Fraction(str(timestamp)), self._window_s)
        if index != self._window_index:
            self._previous = (
                self._current if self._window_index == index - 1 else 0
            )
            self._current = 0
            self._window_index = index
        self._last_timestamp = timestamp

        overlap = 1 - offset / self._window_s
        estimated = self._current + self._previous * overlap
        remaining = self._limit - estimated
        if remaining >= 1:
            self._current += 1
            return Decision(timestamp, True, 0.0, float(remaining - 1))

        threshold = self._limit - 1
        if self._current <= threshold:
            # The previous window's weight decays enough by the next
            # boundary. A denial in this branch implies it has requests.
            delay = self._window_s * (estimated - threshold) / self._previous
        else:
            # Current requests cannot decay until they become previous.
            delay = self._window_s - offset
            delay += self._window_s * Fraction(
                self._current - threshold, self._current
            )
        return Decision(timestamp, False, _delay_as_float(delay), float(remaining))

class Limiter(Protocol):
    def allow(self, timestamp: float) -> Decision:
        ...

def simulate_trace(limiter: Limiter, timestamps: Iterable[float]) -> SimulationResult:
    """Validate the whole trace, then process it on the supplied limiter.

    Validation is eager so a malformed trace cannot partially consume quota.
    A nonempty trace must also start at or after the limiter's last request.
    """
    trace: list[float] = []
    for value in timestamps:
        timestamp = _finite_number(value, "timestamp")
        _check_order(timestamp, trace[-1] if trace else None)
        trace.append(timestamp)

    decisions = tuple(limiter.allow(timestamp) for timestamp in trace)
    return SimulationResult(decisions, sum(not item.allowed for item in decisions))
