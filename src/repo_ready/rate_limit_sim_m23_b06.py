"""Deterministic API quota simulation for requests that each cost one token."""

from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction
from math import inf, isfinite

__all__ = [
    "Decision",
    "SimulationResult",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate_trace",
]

@dataclass(frozen=True)
class Decision:
    """The result of one request, with the quota remaining after the decision.

    A denied request's retry delay assumes no intervening accepted requests.
    An infinite delay means no finite delay can be represented or the bucket
    cannot hold a whole token.
    """

    allowed: bool
    retry_after_s: float
    remaining_tokens: float

@dataclass(frozen=True)
class SimulationResult:
    """Decisions in input order and aggregate counts for this trace only."""

    decisions: tuple[Decision, ...]
    accepted: int
    rejected: int

    @property
    def total(self) -> int:
        return len(self.decisions)

    @property
    def rejection_rate(self) -> float:
        """Rejected fraction, or zero for an empty trace."""
        return self.rejected / self.total if self.total else 0.0

def _number(value: float, name: str) -> Fraction:
    """Use the decimal spelling of a timestamp or quota without rounding drift."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    try:
        finite = isfinite(value)
    except OverflowError:
        finite = False
    if not finite:
        raise ValueError(f"{name} must be a finite number")
    return Fraction(str(value))

def _positive(value: float, name: str) -> Fraction:
    number = _number(value, name)
    if number <= 0:
        raise ValueError(f"{name} must be positive")
    return number

def _timestamp(value: float, previous: Fraction | None) -> Fraction:
    timestamp = _number(value, "timestamp")
    if previous is not None and timestamp < previous:
        raise ValueError("timestamps must be nondecreasing")
    return timestamp

def _retry_seconds(delay: Fraction) -> float:
    try:
        return float(delay)
    except OverflowError:
        return inf

class TokenBucket:
    """A bucket that starts full and refills at ``refill_rate`` tokens per second."""

    def __init__(self, capacity: float, refill_rate: float) -> None:
        self._capacity = _positive(capacity, "capacity")
        self._refill_rate = _positive(refill_rate, "refill_rate")
        self._tokens = self._capacity
        self._last: Fraction | None = None

    def allow(self, timestamp: float) -> Decision:
        """Process a request at ``timestamp`` in seconds."""
        now = _timestamp(timestamp, self._last)
        if self._last is not None:
            self._tokens = min(
                self._capacity, self._tokens + (now - self._last) * self._refill_rate
            )
        self._last = now

        if self._tokens >= 1:
            self._tokens -= 1
            return Decision(True, 0.0, float(self._tokens))
        if self._capacity < 1:
            return Decision(False, inf, float(self._tokens))
        delay = (1 - self._tokens) / self._refill_rate
        return Decision(False, _retry_seconds(delay), float(self._tokens))

class SlidingWindowCounter:
    """Approximate a rolling quota using two counters and constant state.

    Fixed windows are aligned to timestamp zero. The estimate is the current
    window's accepted count plus the previous window's accepted count weighted
    by the fraction of that window still inside the rolling interval.
    """

    def __init__(self, limit: int, window_s: float) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError("limit must be a positive integer")
        _positive(limit, "limit")
        self._limit = limit
        self._window_s = _positive(window_s, "window_s")
        self._last: Fraction | None = None
        self._window: int | None = None
        self._current = 0
        self._previous = 0

    def allow(self, timestamp: float) -> Decision:
        """Process a request at ``timestamp`` in seconds."""
        now = _timestamp(timestamp, self._last)
        window, elapsed = divmod(now, self._window_s)
        if window != self._window:
            adjacent = self._window is not None and window == self._window + 1
            self._previous = self._current if adjacent else 0
            self._current = 0
            self._window = window
        self._last = now

        time_left = self._window_s - elapsed
        remaining = self._limit - self._current
        remaining -= self._previous * time_left / self._window_s
        if remaining >= 1:
            self._current += 1
            return Decision(True, 0.0, float(remaining - 1))

        if self._current == self._limit:
            # The current count cannot decay until it becomes the previous count.
            delay = time_left + self._window_s / self._limit
        else:
            # Within this window, quota recovers at previous / window_s.
            delay = (1 - remaining) * self._window_s / self._previous
        return Decision(False, _retry_seconds(delay), float(remaining))

def simulate_trace(
    limiter: TokenBucket | SlidingWindowCounter, timestamps: Iterable[float]
) -> SimulationResult:
    """Replay a finite trace against the limiter's existing state.

    Validate the entire trace before making any decisions. Identical timestamps
    are permitted and processed in input order.
    """
    trace = tuple(timestamps)
    previous = limiter._last
    for timestamp in trace:
        previous = _timestamp(timestamp, previous)

    decisions = tuple(limiter.allow(timestamp) for timestamp in trace)
    accepted = sum(decision.allowed for decision in decisions)
    return SimulationResult(decisions, accepted, len(decisions) - accepted)
