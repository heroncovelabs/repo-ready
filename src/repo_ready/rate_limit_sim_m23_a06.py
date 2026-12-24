"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven by explicit float timestamps (seconds)
supplied by the caller.  No wall-clock time is read, so every run over the
same trace produces the same decisions.

* :class:`TokenBucket` refills ``rate`` tokens per second up to ``capacity``
  and lets bursts drain the bucket.
* :class:`SlidingWindowCounter` allows at most ``limit`` allowed requests in
  any trailing window of ``window_s`` seconds.

:func:`simulate` replays a bursty trace through a limiter and aggregates the
per-request decisions into :class:`SimulationStats`.

Invalid parameters and non-monotonic or non-finite timestamps raise
``ValueError`` (fail-closed).  Error messages name the offending field but
never echo the rejected value.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Iterable, List, Optional, Sequence

__all__ = [
    "Decision",
    "SimulationStats",
    "SimulationResult",
    "TokenBucket",
    "SlidingWindowCounter",
    "simulate",
]


@dataclass(frozen=True)
class Decision:
    """Outcome for a single request.

    ``retry_after_s`` is ``0.0`` when allowed.  When denied it is the number of
    seconds from the request timestamp until the request would be admitted.
    ``remaining`` is the quota left after the decision (tokens for the bucket,
    free slots in the window for the counter).
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationStats:
    """Aggregate rejection statistics for a simulated trace."""

    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


@dataclass(frozen=True)
class SimulationResult:
    decisions: List[Decision] = field(default_factory=list)
    stats: Optional[SimulationStats] = None


def _finite_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _positive(value: object, name: str) -> float:
    result = _finite_float(value, name)
    if result <= 0.0:
        raise ValueError(f"{name} must be positive")
    return result


def _check_timestamp(timestamp: object, last: Optional[float]) -> float:
    ts = _finite_float(timestamp, "timestamp")
    if last is not None and ts < last:
        raise ValueError("timestamp must not decrease (trace must be monotonic)")
    return ts


class TokenBucket:
    """Token-bucket limiter with explicit timestamps.

    The bucket starts with ``initial_tokens`` (default: full ``capacity``).
    Each call to :meth:`request` refills by ``elapsed * rate`` (capped at
    ``capacity``), then admits the request if ``cost`` tokens are available.
    """

    def __init__(
        self,
        rate: float,
        capacity: float,
        initial_tokens: Optional[float] = None,
        start: float = 0.0,
    ) -> None:
        self.rate = _positive(rate, "rate")
        self.capacity = _positive(capacity, "capacity")
        if initial_tokens is None:
            tokens = self.capacity
        else:
            tokens = _finite_float(initial_tokens, "initial_tokens")
            if tokens < 0.0 or tokens > self.capacity:
                raise ValueError("initial_tokens must be between 0 and capacity")
        self._tokens = tokens
        self._last = _finite_float(start, "start")

    @property
    def tokens(self) -> float:
        """Tokens as of the last processed timestamp."""
        return self._tokens

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        cost_f = _positive(cost, "cost")
        if cost_f > self.capacity:
            raise ValueError("cost must not exceed capacity")
        ts = _check_timestamp(timestamp, self._last)
        elapsed = ts - self._last
        self._tokens = min(self.capacity, self._tokens + elapsed * self.rate)
        self._last = ts
        if self._tokens >= cost_f:
            self._tokens -= cost_f
            return Decision(ts, True, 0.0, self._tokens)
        retry = (cost_f - self._tokens) / self.rate
        return Decision(ts, False, retry, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter limiter with explicit timestamps.

    At most ``limit`` requests are admitted within any trailing window of
    ``window_s`` seconds.  An admitted request at time ``t`` stops counting
    once ``now - t >= window_s``.  Denied requests are not recorded.
    """

    def __init__(self, limit: int, window_s: float, start: float = 0.0) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError("limit must be an integer")
        if limit <= 0:
            raise ValueError("limit must be positive")
        self.limit = limit
        self.window_s = _positive(window_s, "window_s")
        self._last = _finite_float(start, "start")
        self._admitted: deque = deque()

    def request(self, timestamp: float) -> Decision:
        ts = _check_timestamp(timestamp, self._last)
        self._last = ts
        while self._admitted and ts - self._admitted[0] >= self.window_s:
            self._admitted.popleft()
        count = len(self._admitted)
        if count < self.limit:
            self._admitted.append(ts)
            return Decision(ts, True, 0.0, float(self.limit - count - 1))
        # The request is admitted once enough entries have expired so that
        # fewer than ``limit`` remain: that is the entry at index count-limit.
        expiry = self._admitted[count - self.limit]
        retry = expiry + self.window_s - ts
        return Decision(ts, False, retry, 0.0)


def simulate(limiter: object, trace: Iterable[float]) -> SimulationResult:
    """Replay ``trace`` (monotonic float timestamps) through ``limiter``.

    ``limiter`` is a :class:`TokenBucket` or :class:`SlidingWindowCounter`.
    Token buckets are charged a cost of 1 per request.  Returns per-request
    decisions and aggregate statistics.
    """
    if not isinstance(limiter, (TokenBucket, SlidingWindowCounter)):
        raise ValueError("limiter must be a TokenBucket or SlidingWindowCounter")
    decisions: List[Decision] = []
    for timestamp in trace:
        decisions.append(limiter.request(timestamp))
    total = len(decisions)
    allowed = sum(1 for d in decisions if d.allowed)
    rejected = total - allowed
    rejection_rate = rejected / total if total else 0.0
    max_retry = max((d.retry_after_s for d in decisions if not d.allowed), default=0.0)
    stats = SimulationStats(
        total=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rejection_rate,
        max_retry_after_s=max_retry,
    )
    return SimulationResult(decisions=decisions, stats=stats)
