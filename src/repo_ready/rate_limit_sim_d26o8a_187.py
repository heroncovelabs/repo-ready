"""Deterministic API quota simulation for unit-cost requests.

Timestamps are finite seconds on a caller-supplied timeline. Equal timestamps
are allowed and requests at the same timestamp are handled in input order.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction
from math import inf, isfinite, nextafter

@dataclass(frozen=True)
class Decision:
    """The outcome of one request.

    ``remaining_tokens`` is the balance after the request, or the estimated
    unused quota for a sliding window. ``retry_after_s`` is zero on success,
    and on denial assumes that no more requests are admitted before retrying.
    An infinite delay means no finite retry delay can be represented.
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining_tokens: float

@dataclass(frozen=True)
class SimulationResult:
    """Decisions and aggregate statistics for one trace."""

    decisions: tuple[Decision, ...]

    @property
    def total(self) -> int:
        return len(self.decisions)

    @property
    def rejected(self) -> int:
        return sum(not decision.allowed for decision in self.decisions)

    @property
    def accepted(self) -> int:
        return self.total - self.rejected

    @property
    def rejection_rate(self) -> float:
        """Rejected fraction, or zero for an empty trace."""
        return self.rejected / self.total if self.total else 0.0

def _finite_float(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not isfinite(number):
        raise ValueError(f"{name} must be a finite number")
    return number

def _positive_float(value: float, name: str) -> float:
    number = _finite_float(value, name)
    if number <= 0:
        raise ValueError(f"{name} must be positive")
    return number

def _validate_timestamp(timestamp: float, previous: float | None) -> float:
    timestamp = _finite_float(timestamp, "timestamp")
    if previous is not None and timestamp < previous:
        raise ValueError("timestamps must be nondecreasing")
    return timestamp

def _delay_as_float(delay: Fraction) -> float:
    """Round upward so conversion alone does not make a retry premature."""
    try:
        seconds = float(delay)
    except OverflowError:
        return inf
    return nextafter(seconds, inf) if seconds < delay else seconds

class _Limiter:
    def __init__(self) -> None:
        self._last_timestamp: float | None = None

    def allow(self, timestamp: float) -> Decision:
        """Process one request. A denial advances time but spends no quota."""
        timestamp = _validate_timestamp(timestamp, self._last_timestamp)
        decision = self._decide(timestamp)
        self._last_timestamp = timestamp
        return decision

    def _decide(self, timestamp: float) -> Decision:
        raise NotImplementedError

class TokenBucket(_Limiter):
    """A bucket that starts full and refills at ``rate`` tokens per second.

    Capacity is the maximum balance. A positive capacity below one token
    can never admit a unit-cost request.
    """

    def __init__(self, rate: float, capacity: float) -> None:
        super().__init__()
        self._rate = Fraction(_positive_float(rate, "rate"))
        self._capacity = Fraction(_positive_float(capacity, "capacity"))
        self._tokens = self._capacity

    def _decide(self, timestamp: float) -> Decision:
        # Exact arithmetic on the supplied float values prevents repeated
        # updates from losing small refills or accumulating rounding error.
        if self._last_timestamp is not None:
            elapsed = Fraction(timestamp) - Fraction(self._last_timestamp)
            self._tokens = min(self._capacity, self._tokens + elapsed * self._rate)

        if self._tokens >= 1:
            self._tokens -= 1
            return Decision(timestamp, True, 0.0, float(self._tokens))

        retry = (
            inf
            if self._capacity < 1
            else _delay_as_float((1 - self._tokens) / self._rate)
        )
        return Decision(timestamp, False, retry, float(self._tokens))

class SlidingWindowCounter(_Limiter):
    """Approximate a rolling quota using two adjacent fixed-window counts.

    Windows are aligned to time zero and include their start but not their
    end. Admission uses the current accepted count plus the previous accepted
    count weighted by the fraction of the current window still left.
    """

    def __init__(self, limit: int, window_s: float) -> None:
        super().__init__()
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer")
        _finite_float(limit, "limit")
        self._limit = limit
        self._window_s = Fraction(_positive_float(window_s, "window_s"))
        self._window: int | None = None
        self._current = 0
        self._previous = 0

    def _decide(self, timestamp: float) -> Decision:
        window, elapsed = divmod(Fraction(timestamp), self._window_s)
        if window != self._window:
            self._previous = self._current if self._window == window - 1 else 0
            self._current = 0
            self._window = window

        time_left = self._window_s - elapsed
        used = self._current + self._previous * time_left / self._window_s
        remaining = self._limit - used
        if remaining >= 1:
            self._current += 1
            return Decision(timestamp, True, 0.0, float(remaining - 1))

        if self._current < self._limit:
            # The previous count decays enough within this window (or at
            # its end). A denial in this branch implies previous > 0.
            delay = (1 - remaining) * self._window_s / self._previous
        else:
            # The current window is full. At rollover its count becomes
            # the previous count; then one unit of quota must decay.
            delay = time_left + self._window_s / self._current
        return Decision(timestamp, False, _delay_as_float(delay), float(remaining))

def simulate(
    limiter: TokenBucket | SlidingWindowCounter, timestamps: Iterable[float]
) -> SimulationResult:
    """Validate a trace, replay it against ``limiter``, and return its results.

    A valid trace advances the supplied limiter. If any timestamp is invalid,
    including one earlier than the limiter's last request, nothing is replayed.
    """
    validated = []
    previous = limiter._last_timestamp
    for timestamp in timestamps:
        previous = _validate_timestamp(timestamp, previous)
        validated.append(previous)
    return SimulationResult(tuple(limiter.allow(timestamp) for timestamp in validated))
