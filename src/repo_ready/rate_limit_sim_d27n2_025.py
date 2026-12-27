"""Deterministic rate-limit simulators for API quotas.

Pure standard library.  Both limiters are driven by explicit float timestamps
(seconds); nothing reads the wall clock, so every run over the same trace
produces identical decisions.

- :class:`TokenBucket`: holds up to ``capacity`` tokens and refills at ``rate``
  tokens per second.  A request costing ``cost`` tokens is allowed when that
  many tokens are available; the bucket starts full, so bursts up to
  ``capacity`` are absorbed.
- :class:`SlidingWindowCounter`: allows at most ``limit`` requests whose
  timestamps fall in the trailing window ``(now - window_s, now]``.

:func:`simulate` replays a trace of ``(timestamp, cost)`` requests through a
limiter and returns per-request :class:`Decision` records plus aggregate
:class:`SimulationStats`.  Invalid parameters and non-monotonic traces raise
``ValueError``; the simulation fails closed rather than guessing.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field

__all__ = [
    "Decision",
    "SimulationStats",
    "SimulationResult",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate",
]


def _finite_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return result


def _positive(value: object, name: str) -> float:
    result = _finite_float(value, name)
    if result <= 0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return result


def _timestamp(value: object, name: str = "timestamp") -> float:
    result = _finite_float(value, name)
    if result < 0:
        raise ValueError(f"{name} must be non-negative, got {value!r}")
    return result


@dataclass(frozen=True)
class Decision:
    """Outcome for one request.

    ``remaining`` is the quota left after the decision (tokens for a bucket,
    free slots in the window for a counter).  ``retry_after_s`` is 0.0 when the
    request was allowed, otherwise the seconds until it would be allowed.
    """

    timestamp: float
    cost: float
    allowed: bool
    remaining: float
    retry_after_s: float


@dataclass(frozen=True)
class SimulationStats:
    """Aggregate counts over a simulated trace."""

    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions plus aggregate statistics."""

    decisions: tuple[Decision, ...] = field(default=())
    stats: SimulationStats = SimulationStats(0, 0, 0, 0.0, 0.0)


class TokenBucket:
    """Token-bucket limiter with explicit-timestamp refill.

    The bucket starts full at time ``start`` (default 0.0).
    """

    def __init__(self, rate: float, capacity: float, start: float = 0.0) -> None:
        self.rate = _positive(rate, "rate")
        self.capacity = _positive(capacity, "capacity")
        self._tokens = self.capacity
        self._last = _timestamp(start, "start")

    @property
    def tokens(self) -> float:
        """Tokens available as of the last processed timestamp."""
        return self._tokens

    @property
    def last_timestamp(self) -> float:
        return self._last

    def _refill(self, now: float) -> None:
        if now < self._last:
            raise ValueError(
                f"timestamp {now!r} is earlier than previous timestamp {self._last!r}"
            )
        elapsed = now - self._last
        self._tokens = min(self.capacity, self._tokens + elapsed * self.rate)
        self._last = now

    def try_acquire(self, now: float, cost: float = 1.0) -> Decision:
        """Attempt to take ``cost`` tokens at time ``now``.

        Raises ``ValueError`` if ``now`` precedes the previous call, if
        ``cost`` is not positive, or if ``cost`` exceeds ``capacity`` (such a
        request could never be allowed).
        """
        now = _timestamp(now)
        cost = _positive(cost, "cost")
        if cost > self.capacity:
            raise ValueError(
                f"cost {cost!r} exceeds bucket capacity {self.capacity!r}"
            )
        self._refill(now)
        if self._tokens + 1e-12 >= cost:
            self._tokens = max(0.0, self._tokens - cost)
            return Decision(now, cost, True, self._tokens, 0.0)
        retry_after = (cost - self._tokens) / self.rate
        return Decision(now, cost, False, self._tokens, retry_after)


class SlidingWindowCounter:
    """Sliding-window counter allowing ``limit`` requests per ``window_s``.

    Only allowed requests occupy slots.  A request at time ``t`` counts against
    earlier allowed requests with timestamps in ``(t - window_s, t]``.
    """

    def __init__(self, limit: int, window_s: float, start: float = 0.0) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError(f"limit must be an integer, got {limit!r}")
        if limit <= 0:
            raise ValueError(f"limit must be positive, got {limit!r}")
        self.limit = limit
        self.window_s = _positive(window_s, "window_s")
        self._last = _timestamp(start, "start")
        self._allowed: list[float] = []

    @property
    def last_timestamp(self) -> float:
        return self._last

    def _prune(self, now: float) -> None:
        cutoff = now - self.window_s
        self._allowed = [t for t in self._allowed if t > cutoff]

    def try_acquire(self, now: float, cost: float = 1.0) -> Decision:
        """Attempt one request at ``now``.

        ``cost`` must be exactly 1 (each request occupies one slot).  Raises
        ``ValueError`` on a non-monotonic timestamp or an invalid cost.
        """
        now = _timestamp(now)
        if now < self._last:
            raise ValueError(
                f"timestamp {now!r} is earlier than previous timestamp {self._last!r}"
            )
        if _finite_float(cost, "cost") != 1.0:
            raise ValueError(f"cost must be 1 for a sliding window, got {cost!r}")
        self._last = now
        self._prune(now)
        used = len(self._allowed)
        if used < self.limit:
            self._allowed.append(now)
            return Decision(now, 1.0, True, float(self.limit - used - 1), 0.0)
        # Denied: the oldest in-window request must expire before a slot opens.
        oldest = self._allowed[0]
        retry_after = oldest + self.window_s - now
        return Decision(now, 1.0, False, 0.0, retry_after)


def simulate(limiter, trace: Iterable[tuple[float, float]]) -> SimulationResult:
    """Replay ``trace`` through ``limiter`` and collect decisions and stats.

    ``trace`` is an iterable of ``(timestamp, cost)`` pairs.  Timestamps must be
    non-decreasing; a pair that is malformed or out of order raises
    ``ValueError`` before any later request is processed.
    """
    if not hasattr(limiter, "try_acquire"):
        raise ValueError("limiter must provide try_acquire(now, cost)")
    decisions: list[Decision] = []
    previous: float | None = None
    for index, item in enumerate(trace):
        try:
            timestamp, cost = item
        except (TypeError, ValueError):
            raise ValueError(
                f"trace item {index} must be a (timestamp, cost) pair, got {item!r}"
            ) from None
        timestamp = _timestamp(timestamp)
        if previous is not None and timestamp < previous:
            raise ValueError(
                f"trace timestamps must be non-decreasing: {timestamp!r} follows {previous!r}"
            )
        previous = timestamp
        decisions.append(limiter.try_acquire(timestamp, cost))

    total = len(decisions)
    allowed = sum(1 for d in decisions if d.allowed)
    rejected = total - allowed
    stats = SimulationStats(
        total=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=(rejected / total) if total else 0.0,
        max_retry_after_s=max((d.retry_after_s for d in decisions), default=0.0),
    )
    return SimulationResult(decisions=tuple(decisions), stats=stats)
