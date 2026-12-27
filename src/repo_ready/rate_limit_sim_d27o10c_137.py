"""Deterministic rate-limit simulators: token bucket and sliding-window counter.

Pure standard library.  Time is supplied explicitly as float seconds on every
call; nothing reads the wall clock, so simulations are fully reproducible.

- :class:`TokenBucket` refills ``rate_per_s`` tokens per second up to
  ``capacity``; a request costing ``cost`` tokens is allowed when enough tokens
  are available.  Bursts up to ``capacity`` are absorbed immediately.
- :class:`SlidingWindowCounter` allows at most ``limit`` requests within any
  window of ``window_s`` seconds ending at the current time.

Both limiters return a :class:`Decision` per request.  :func:`simulate` replays
a trace of ``(timestamp, cost)`` pairs (timestamps must be non-decreasing) and
returns a :class:`SimulationResult` with aggregate rejection statistics.

Invalid parameters, negative or non-finite timestamps and out-of-order traces
raise :class:`ValueError`.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "Decision",
    "SimulationResult",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate",
]


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``remaining`` is the tokens left (token bucket) or the quota slots left in
    the window (sliding window) after the decision.  ``retry_after_s`` is 0.0
    for allowed requests and the earliest wait before a retry would succeed
    for denied ones.
    """

    timestamp: float
    allowed: bool
    remaining: float
    retry_after_s: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions plus aggregate statistics for a trace."""

    decisions: tuple[Decision, ...]
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


def _check_timestamp(now: float) -> float:
    if isinstance(now, bool) or not isinstance(now, (int, float)):
        raise ValueError(f"timestamp must be a number, got {now!r}")
    value = float(now)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"timestamp must be finite and >= 0, got {now!r}")
    return value


def _check_positive(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")
    return number


class TokenBucket:
    """Token-bucket limiter driven by explicit timestamps.

    The bucket starts full unless ``initial_tokens`` is given.  Time must not
    move backwards between calls.
    """

    def __init__(
        self,
        rate_per_s: float,
        capacity: float,
        initial_tokens: float | None = None,
    ) -> None:
        self.rate_per_s = _check_positive(rate_per_s, "rate_per_s")
        self.capacity = _check_positive(capacity, "capacity")
        if initial_tokens is None:
            self._tokens = self.capacity
        else:
            if isinstance(initial_tokens, bool) or not isinstance(initial_tokens, (int, float)):
                raise ValueError(f"initial_tokens must be a number, got {initial_tokens!r}")
            tokens = float(initial_tokens)
            if not math.isfinite(tokens) or tokens < 0 or tokens > self.capacity:
                raise ValueError(
                    f"initial_tokens must be within [0, capacity], got {initial_tokens!r}"
                )
            self._tokens = tokens
        self._last: float | None = None

    @property
    def tokens(self) -> float:
        """Tokens as of the last processed request (no refill applied)."""
        return self._tokens

    def _refill(self, now: float) -> None:
        if self._last is None:
            self._last = now
            return
        if now < self._last:
            raise ValueError(
                f"timestamps must be non-decreasing: {now!r} < {self._last!r}"
            )
        elapsed = now - self._last
        self._tokens = min(self.capacity, self._tokens + elapsed * self.rate_per_s)
        self._last = now

    def try_acquire(self, now: float, cost: float = 1.0) -> Decision:
        """Attempt to take ``cost`` tokens at time ``now``."""
        now = _check_timestamp(now)
        cost = _check_positive(cost, "cost")
        if cost > self.capacity:
            raise ValueError(f"cost {cost!r} exceeds capacity {self.capacity!r}")
        self._refill(now)
        if self._tokens + 1e-12 >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(now, True, self._tokens, 0.0)
        wait = (cost - self._tokens) / self.rate_per_s
        return Decision(now, False, self._tokens, wait)


class SlidingWindowCounter:
    """Sliding-window counter allowing ``limit`` requests per ``window_s``.

    Only allowed requests occupy window slots.  A request at time ``t`` is
    allowed when fewer than ``limit`` allowed requests fall in ``(t - window_s, t]``.
    """

    def __init__(self, limit: int, window_s: float) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError(f"limit must be an integer, got {limit!r}")
        if limit <= 0:
            raise ValueError(f"limit must be > 0, got {limit!r}")
        self.limit = limit
        self.window_s = _check_positive(window_s, "window_s")
        self._events: deque[float] = deque()
        self._last: float | None = None

    def _expire(self, now: float) -> None:
        cutoff = now - self.window_s
        while self._events and self._events[0] <= cutoff:
            self._events.popleft()

    def try_acquire(self, now: float, cost: float = 1.0) -> Decision:
        """Attempt one request at time ``now``.

        ``cost`` must be 1 (the window counts whole requests).
        """
        now = _check_timestamp(now)
        if cost != 1:
            raise ValueError(f"sliding window counts single requests; cost must be 1, got {cost!r}")
        if self._last is not None and now < self._last:
            raise ValueError(f"timestamps must be non-decreasing: {now!r} < {self._last!r}")
        self._last = now
        self._expire(now)
        if len(self._events) < self.limit:
            self._events.append(now)
            return Decision(now, True, float(self.limit - len(self._events)), 0.0)
        wait = self._events[0] + self.window_s - now
        return Decision(now, False, 0.0, max(0.0, wait))


def simulate(
    limiter: TokenBucket | SlidingWindowCounter,
    trace: Iterable[tuple[float, float]],
) -> SimulationResult:
    """Replay ``trace`` of ``(timestamp, cost)`` pairs through ``limiter``.

    Timestamps must be non-decreasing; an empty trace yields zero statistics.
    Sliding-window limiters require ``cost`` of 1.
    """
    decisions: list[Decision] = []
    previous: float | None = None
    for item in trace:
        try:
            timestamp, cost = item
        except (TypeError, ValueError):
            raise ValueError(f"trace entries must be (timestamp, cost) pairs, got {item!r}") from None
        now = _check_timestamp(timestamp)
        if previous is not None and now < previous:
            raise ValueError(f"trace timestamps must be non-decreasing: {now!r} < {previous!r}")
        previous = now
        decisions.append(limiter.try_acquire(now, cost))

    allowed = sum(1 for d in decisions if d.allowed)
    rejected = len(decisions) - allowed
    rate = rejected / len(decisions) if decisions else 0.0
    max_retry = max((d.retry_after_s for d in decisions), default=0.0)
    return SimulationResult(
        decisions=tuple(decisions),
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rate,
        max_retry_after_s=max_retry,
    )
