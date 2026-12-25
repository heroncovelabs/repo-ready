"""Simulate unit-cost API requests without consulting a clock.

Timestamps are finite seconds on a caller-supplied timeline. Equal timestamps
are allowed and represent a burst; requests are processed in input order.
Quota calculations use exact arithmetic on the decimal representations of the
input floats, with results converted back to floats at the public boundary.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction
from math import inf, isfinite

@dataclass(frozen=True)
class Decision:
    """Result for one request.

    ``retry_after_s`` is zero on success. On rejection it is the delay until
    one request could be accepted if no other requests consume quota first, or
    infinity if no finite float delay can be reported. ``remaining_tokens``
    is the available quota after the decision, including fractional headroom.
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining_tokens: float

@dataclass(frozen=True)
class SimulationResult:
    """Ordered decisions and rejection statistics for a single trace."""

    decisions: tuple[Decision, ...]
    total_requests: int
    allowed_requests: int
    rejected_requests: int
    rejection_rate: float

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

def _positive_fraction(value: float, name: str) -> Fraction:
    number = _finite_number(value, name)
    if number <= 0:
        raise ValueError(f"{name} must be positive")
    return Fraction(str(number))

def _seconds(delay: Fraction) -> float:
    try:
        return float(delay)
    except OverflowError:
        return inf

class _Limiter:
    def __init__(self) -> None:
        self._last_timestamp: float | None = None

    def allow(self, timestamp: float) -> Decision:
        """Process one request; invalid timestamps leave the limiter unchanged."""
        timestamp = _finite_number(timestamp, "timestamp")
        if self._last_timestamp is not None and timestamp < self._last_timestamp:
            raise ValueError("timestamps must be nondecreasing")
        return self._record(timestamp)

    def _record(self, timestamp: float) -> Decision:
        decision = self._decide(timestamp, Fraction(str(timestamp)))
        self._last_timestamp = timestamp
        return decision

    def _decide(self, timestamp: float, now: Fraction) -> Decision:
        raise NotImplementedError

class TokenBucket(_Limiter):
    """Start with a full bucket and refill continuously at ``refill_rate``.

    Capacity is measured in tokens and refill rate in tokens per second.
    Each accepted request spends one token. A capacity below one token can
    never admit a unit-cost request, even once the bucket is full.
    """

    def __init__(self, capacity: float, refill_rate: float) -> None:
        super().__init__()
        self._capacity = _positive_fraction(capacity, "capacity")
        self._refill_rate = _positive_fraction(refill_rate, "refill_rate")
        self._tokens = self._capacity
        self._refill_timestamp: Fraction | None = None

    def _decide(self, timestamp: float, now: Fraction) -> Decision:
        if self._refill_timestamp is not None:
            elapsed = now - self._refill_timestamp
            self._tokens = min(
                self._capacity, self._tokens + elapsed * self._refill_rate
            )
        self._refill_timestamp = now

        if self._tokens >= 1:
            self._tokens -= 1
            return Decision(timestamp, True, 0.0, float(self._tokens))

        retry = (
            inf
            if self._capacity < 1
            else _seconds((1 - self._tokens) / self._refill_rate)
        )
        return Decision(timestamp, False, retry, float(self._tokens))

class SlidingWindowCounter(_Limiter):
    """Limit requests using two counters in windows aligned to timestamp zero.

    Estimated usage is the current window's accepted count plus the previous
    window's accepted count weighted by the fraction of the window remaining.
    A request is accepted only if adding it keeps estimated usage at or below
    ``limit``. Rejected requests do not increment either counter.
    """

    def __init__(self, limit: int, window_s: float) -> None:
        super().__init__()
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer")
        _finite_number(limit, "limit")
        self._limit = limit
        self._window = _positive_fraction(window_s, "window_s")
        self._index: int | None = None
        self._previous = 0
        self._current = 0

    def _decide(self, timestamp: float, now: Fraction) -> Decision:
        index, offset = divmod(now, self._window)
        if index != self._index:
            adjacent = self._index is not None and index == self._index + 1
            self._previous = self._current if adjacent else 0
            self._current = 0
            self._index = index

        remaining = (
            self._limit
            - self._current
            - self._previous * (self._window - offset) / self._window
        )
        if remaining >= 1:
            self._current += 1
            return Decision(timestamp, True, 0.0, float(remaining - 1))

        if self._current == self._limit:
            # The current count cannot decay until it becomes the previous
            # count at rollover. It then needs to decay by one full request.
            delay = self._window - offset + self._window / self._limit
        else:
            # Usage can fall enough in this window. Solve for the offset
            # at which the weighted previous count leaves one free request.
            target_offset = self._window * (
                self._previous + self._current + 1 - self._limit
            ) / self._previous
            delay = target_offset - offset
        return Decision(timestamp, False, _seconds(delay), float(remaining))

def simulate_trace(
    limiter: TokenBucket | SlidingWindowCounter,
    timestamps: Iterable[float],
) -> SimulationResult:
    """Process a trace against the limiter's existing state.

    Validate the entire iterable before applying any request, so an invalid
    trace raises ValueError without consuming quota or advancing time.
    """
    validated: list[float] = []
    previous = limiter._last_timestamp
    for value in timestamps:
        timestamp = _finite_number(value, "timestamp")
        if previous is not None and timestamp < previous:
            raise ValueError("timestamps must be nondecreasing")
        validated.append(timestamp)
        previous = timestamp

    decisions = tuple(limiter._record(timestamp) for timestamp in validated)
    total = len(decisions)
    allowed = sum(decision.allowed for decision in decisions)
    rejected = total - allowed
    return SimulationResult(
        decisions=decisions,
        total_requests=total,
        allowed_requests=allowed,
        rejected_requests=rejected,
        rejection_rate=rejected / total if total else 0.0,
    )
