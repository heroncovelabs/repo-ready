"""Deterministic rate-limit simulators for API quotas.

Two limiters share one interface, ``request(timestamp, cost)``:

* :class:`TokenBucket` holds up to ``capacity`` tokens, refilled continuously
  at ``refill_rate`` tokens per second.
* :class:`SlidingWindowCounter` counts admitted cost in fixed windows and
  estimates the sliding total as ``previous * (1 - elapsed / window_s) +
  current``, where ``elapsed`` is the time since the current window began.

:func:`simulate` replays a request trace through either limiter and returns
every :class:`Decision` plus aggregate :class:`RejectionStats`.

Time only comes from the timestamps passed in; the clock is never read.  State
is kept as exact fractions of the decimal values the input floats print as, so
0.7 seconds at 10 tokens per second is exactly 7 tokens and long traces do not
accumulate rounding error.  Invalid input raises ``ValueError`` and leaves the
limiter unchanged.
"""

from __future__ import annotations

import copy
import math
from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class Request:
    """One trace entry: when the request arrives and how many tokens it costs."""

    timestamp: float
    cost: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "timestamp", _finite(self.timestamp, "timestamp"))
        object.__setattr__(self, "cost", _positive(self.cost, "cost"))


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``remaining_tokens`` is the quota left after the decision, rounded down.
    ``retry_after_s`` is 0.0 when allowed; otherwise the same request is
    allowed at ``timestamp + retry_after_s`` if nothing else is admitted
    first.  It is ``math.inf`` if that time is too large for a float.
    """

    timestamp: float
    cost: float
    allowed: bool
    remaining_tokens: float
    retry_after_s: float

    def to_dict(self) -> dict[str, object]:
        return {
            "timestamp": self.timestamp,
            "cost": self.cost,
            "allowed": self.allowed,
            "remaining_tokens": self.remaining_tokens,
            "retry_after_s": self.retry_after_s,
        }


@dataclass(frozen=True)
class RejectionStats:
    """Aggregate results; ``rejection_rate`` is 0.0 for an empty trace."""

    total_requests: int
    allowed: int
    denied: int
    rejection_rate: float
    max_consecutive_denied: int
    max_retry_after_s: float

    def to_dict(self) -> dict[str, object]:
        return {
            "total_requests": self.total_requests,
            "allowed": self.allowed,
            "denied": self.denied,
            "rejection_rate": self.rejection_rate,
            "max_consecutive_denied": self.max_consecutive_denied,
            "max_retry_after_s": self.max_retry_after_s,
        }


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions in trace order and their aggregate stats."""

    decisions: tuple[Decision, ...]
    stats: RejectionStats

    def to_dict(self) -> dict[str, object]:
        return {
            "decisions": [decision.to_dict() for decision in self.decisions],
            "stats": self.stats.to_dict(),
        }


class RateLimiter(ABC):
    """Input validation and clock handling shared by both limiters."""

    def __init__(self, max_cost: float, start_time: float) -> None:
        self.start_time = _finite(start_time, "start_time")
        self._max_cost = _exact(max_cost)
        self.reset()

    def reset(self) -> None:
        """Return to the initial state at ``start_time``."""
        self._now = _exact(self.start_time)
        self._reset_state()

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Decide one request and, if it is allowed, charge its cost.

        Timestamps may repeat but not decrease, nor precede ``start_time``.
        A cost the limiter could never admit is rejected with ``ValueError``.
        """
        req = Request(timestamp, cost)
        now, exact_cost = _exact(req.timestamp), _exact(req.cost)
        if now < self._now:
            raise ValueError(
                f"timestamps must be non-decreasing: {req.timestamp} is before "
                f"{float(self._now)}"
            )
        if exact_cost > self._max_cost:
            raise ValueError(f"cost {req.cost} exceeds the limit of {float(self._max_cost)}")
        self._advance(now)
        self._now = now
        allowed = exact_cost <= self._available()
        retry_after_s = 0.0
        if allowed:
            self._charge(exact_cost)
        else:
            retry_after_s = _wait_seconds(req.timestamp, self._ready_time(exact_cost))
        return Decision(
            timestamp=req.timestamp,
            cost=req.cost,
            allowed=allowed,
            remaining_tokens=_round_down(self._available()),
            retry_after_s=retry_after_s,
        )

    @abstractmethod
    def _reset_state(self) -> None:
        """Restore the initial quota state."""

    @abstractmethod
    def _advance(self, now: Fraction) -> None:
        """Update state for time passing from ``self._now`` to ``now``."""

    @abstractmethod
    def _available(self) -> Fraction:
        """Return the largest cost that is admissible at ``self._now``."""

    @abstractmethod
    def _charge(self, cost: Fraction) -> None:
        """Consume ``cost`` from the quota."""

    @abstractmethod
    def _ready_time(self, cost: Fraction) -> Fraction:
        """Return the earliest time a currently denied ``cost`` is admissible."""


class TokenBucket(RateLimiter):
    """Token bucket: bursts up to ``capacity``, ``refill_rate`` tokens per second.

    The bucket starts full unless ``initial_tokens`` is given.
    """

    def __init__(
        self,
        capacity: float,
        refill_rate: float,
        *,
        initial_tokens: float | None = None,
        start_time: float = 0.0,
    ) -> None:
        self.capacity = _positive(capacity, "capacity")
        self.refill_rate = _positive(refill_rate, "refill_rate")
        self.initial_tokens = (
            self.capacity if initial_tokens is None else _finite(initial_tokens, "initial_tokens")
        )
        if not 0 <= self.initial_tokens <= self.capacity:
            raise ValueError("initial_tokens must be between 0 and capacity")
        self._rate = _exact(self.refill_rate)
        super().__init__(self.capacity, start_time)

    def _reset_state(self) -> None:
        self._tokens = _exact(self.initial_tokens)

    def _advance(self, now: Fraction) -> None:
        self._tokens = min(self._max_cost, self._tokens + (now - self._now) * self._rate)

    def _available(self) -> Fraction:
        return self._tokens

    def _charge(self, cost: Fraction) -> None:
        self._tokens -= cost

    def _ready_time(self, cost: Fraction) -> Fraction:
        return self._now + (cost - self._tokens) / self._rate


class SlidingWindowCounter(RateLimiter):
    """Sliding-window counter: about ``limit`` cost per ``window_s`` seconds.

    Window boundaries fall at ``start_time`` plus multiples of ``window_s``.
    Only admitted requests are counted.
    """

    def __init__(self, limit: float, window_s: float, *, start_time: float = 0.0) -> None:
        self.limit = _positive(limit, "limit")
        self.window_s = _positive(window_s, "window_s")
        self._window = _exact(self.window_s)
        super().__init__(self.limit, start_time)

    def _reset_state(self) -> None:
        self._window_start = self._now
        self._previous = Fraction(0)
        self._current = Fraction(0)

    def _advance(self, now: Fraction) -> None:
        windows = (now - self._window_start) // self._window
        if windows:
            self._previous = self._current if windows == 1 else Fraction(0)
            self._current = Fraction(0)
            self._window_start += windows * self._window

    def _available(self) -> Fraction:
        elapsed = (self._now - self._window_start) / self._window
        return self._max_cost - self._previous * (1 - elapsed) - self._current

    def _charge(self, cost: Fraction) -> None:
        self._current += cost

    def _ready_time(self, cost: Fraction) -> Fraction:
        room = self._max_cost - cost
        if self._current <= room:
            # Enough of the previous window decays before this window ends.
            elapsed = 1 - (room - self._current) / self._previous
        else:
            # The current count must itself decay during the next window.
            elapsed = 2 - room / self._current
        return self._window_start + elapsed * self._window


def simulate(limiter: RateLimiter, trace: Iterable[Request | float]) -> SimulationResult:
    """Replay ``trace`` through a fresh copy of ``limiter``.

    Trace items are :class:`Request` objects or bare timestamps, which cost
    one token; repeat a timestamp to model a burst.  ``limiter`` itself is not
    modified, so repeated calls give identical results.

    Raises ``ValueError`` if any item is invalid or timestamps decrease.
    """
    if not isinstance(limiter, RateLimiter):
        raise TypeError("limiter must be a TokenBucket or SlidingWindowCounter")
    if not isinstance(trace, Iterable):
        raise ValueError("trace must be an iterable of requests")
    # Limiter state is all immutable values, so a shallow copy is independent.
    run = copy.copy(limiter)
    run.reset()
    decisions: list[Decision] = []
    denied = streak = longest_streak = 0
    for item in trace:
        req = item if isinstance(item, Request) else Request(item)
        decision = run.request(req.timestamp, req.cost)
        decisions.append(decision)
        if decision.allowed:
            streak = 0
        else:
            denied += 1
            streak += 1
            longest_streak = max(longest_streak, streak)
    total = len(decisions)
    stats = RejectionStats(
        total_requests=total,
        allowed=total - denied,
        denied=denied,
        rejection_rate=denied / total if total else 0.0,
        max_consecutive_denied=longest_streak,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
    return SimulationResult(tuple(decisions), stats)


def _finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    try:
        number = float(value)
    except OverflowError:
        raise ValueError(f"{name} must be finite") from None
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _positive(value: object, name: str) -> float:
    number = _finite(value, name)
    if number <= 0:
        raise ValueError(f"{name} must be positive")
    return number


def _exact(value: float) -> Fraction:
    """Return the decimal value that ``value`` prints as, exactly."""
    return Fraction(repr(value))


def _round_down(value: Fraction) -> float:
    number = float(value)
    return math.nextafter(number, -math.inf) if _exact(number) > value else number


def _wait_seconds(now: float, ready: Fraction) -> float:
    """Return a wait such that the float sum ``now + wait`` reaches ``ready``."""
    try:
        target = float(ready)
        wait = float(ready - _exact(now))
    except OverflowError:
        return math.inf
    if _exact(target) < ready:
        target = math.nextafter(target, math.inf)
    if now + wait < target:
        wait = target - now
        while now + wait < target:
            wait = math.nextafter(wait, math.inf)
    return wait
