"""Deterministic rate-limit simulators for API quotas.

Pure standard library.  Two limiters are driven by explicit float timestamps
supplied by the caller; no wall-clock time is ever read:

- :class:`TokenBucket`: holds up to ``capacity`` tokens, refilled continuously
  at ``rate`` tokens per second.  A request of ``cost`` tokens is admitted when
  the bucket holds at least ``cost`` tokens, which allows bursts up to
  ``capacity`` followed by a steady rate.
- :class:`SlidingWindowCounter`: admits at most ``limit`` requests within any
  window of ``window_s`` seconds.  An admitted request at time ``t`` stops
  counting once ``now - t >= window_s``.

Each ``offer`` returns a :class:`Decision` with the allow/deny outcome, the
``retry_after_s`` until the request would be admitted (``0.0`` when allowed),
and the ``remaining`` quota after the decision.  :func:`simulate` replays a
whole trace and aggregates :class:`RejectionStats`.

Invalid parameters, non-finite or non-numeric values, and timestamps that move
backwards raise :class:`ValueError` (fail-closed).
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "Decision",
    "RejectionStats",
    "SimulationResult",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate",
]

# Tolerance absorbing float rounding when comparing token counts to costs.
_EPS = 1e-9


@dataclass(frozen=True)
class Decision:
    """Outcome of one request: ``remaining`` is the quota left after it."""

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class RejectionStats:
    """Aggregate counts for a simulated trace; ``rejection_rate`` is 0.0 when empty."""

    total: int
    allowed: int
    denied: int
    rejection_rate: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions in trace order plus the aggregate statistics."""

    decisions: tuple[Decision, ...]
    stats: RejectionStats


def _number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return result


def _positive(name: str, value: object) -> float:
    result = _number(name, value)
    if result <= 0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return result


def _timestamp(value: object, previous: float | None) -> float:
    result = _number("timestamp", value)
    if previous is not None and result < previous:
        raise ValueError(
            f"timestamp {result!r} is earlier than previous timestamp {previous!r}"
        )
    return result


class TokenBucket:
    """Token-bucket limiter with continuous refill and explicit timestamps."""

    def __init__(
        self,
        rate: float,
        capacity: float,
        initial_tokens: float | None = None,
    ) -> None:
        self.rate = _positive("rate", rate)
        self.capacity = _positive("capacity", capacity)
        if initial_tokens is None:
            tokens = self.capacity
        else:
            tokens = _number("initial_tokens", initial_tokens)
            if tokens < 0 or tokens > self.capacity:
                raise ValueError(
                    f"initial_tokens must be within [0, capacity={self.capacity}], "
                    f"got {initial_tokens!r}"
                )
        self._tokens = tokens
        self._last: float | None = None

    @property
    def tokens(self) -> float:
        """Tokens currently held, as of the last processed timestamp."""
        return self._tokens

    def offer(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Decide one request of ``cost`` tokens arriving at ``timestamp``."""
        now = _timestamp(timestamp, self._last)
        needed = _positive("cost", cost)
        if needed > self.capacity:
            raise ValueError(
                f"cost {needed!r} exceeds bucket capacity {self.capacity!r}"
            )
        if self._last is not None:
            self._tokens = min(
                self.capacity, self._tokens + (now - self._last) * self.rate
            )
        self._last = now
        if self._tokens + _EPS >= needed:
            self._tokens = max(0.0, self._tokens - needed)
            return Decision(now, True, 0.0, self._tokens)
        retry_after = (needed - self._tokens) / self.rate
        return Decision(now, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter admitting at most ``limit`` requests per window."""

    def __init__(self, limit: int, window_s: float) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError(f"limit must be an integer, got {limit!r}")
        if limit < 1:
            raise ValueError(f"limit must be at least 1, got {limit!r}")
        self.limit = limit
        self.window_s = _positive("window_s", window_s)
        self._admitted: deque[float] = deque()
        self._last: float | None = None

    def offer(self, timestamp: float) -> Decision:
        """Decide one request arriving at ``timestamp``."""
        now = _timestamp(timestamp, self._last)
        self._last = now
        while self._admitted and now - self._admitted[0] >= self.window_s:
            self._admitted.popleft()
        if len(self._admitted) < self.limit:
            self._admitted.append(now)
            return Decision(now, True, 0.0, float(self.limit - len(self._admitted)))
        retry_after = self._admitted[0] + self.window_s - now
        return Decision(now, False, retry_after, 0.0)


def simulate(
    limiter: TokenBucket | SlidingWindowCounter,
    timestamps: Iterable[float],
) -> SimulationResult:
    """Replay ``timestamps`` (non-decreasing request times) through ``limiter``.

    The whole trace is validated before the limiter is touched, so a malformed
    trace raises :class:`ValueError` without mutating the limiter.
    """
    trace: list[float] = []
    previous: float | None = None
    for raw in timestamps:
        previous = _timestamp(raw, previous)
        trace.append(previous)

    decisions = tuple(limiter.offer(t) for t in trace)
    total = len(decisions)
    allowed = sum(1 for d in decisions if d.allowed)
    denied = total - allowed
    stats = RejectionStats(
        total=total,
        allowed=allowed,
        denied=denied,
        rejection_rate=denied / total if total else 0.0,
    )
    return SimulationResult(decisions=decisions, stats=stats)
