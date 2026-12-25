"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven by explicit float timestamps (seconds)
supplied by the caller.  No wall-clock functions are used, so every run is
reproducible:

* ``TokenBucket`` refills ``rate`` tokens per second up to ``capacity`` and
  absorbs bursts of up to ``capacity`` requests.
* ``SlidingWindowCounter`` allows at most ``limit`` requests in any half-open
  window ``(t - window_s, t]``.

``simulate`` replays a bursty trace of timestamps through a limiter and returns
per-request decisions plus aggregate rejection statistics.  Invalid parameters
and non-monotonic or non-finite timestamps raise ``ValueError`` (fail-closed):
the trace is validated in full before any request is processed.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Union

Timestamp = Union[int, float]


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request.

    ``retry_after_s`` is ``0.0`` for allowed requests.  ``remaining`` is the
    number of tokens (token bucket) or free slots (sliding window) left after
    the decision.
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class RejectionStats:
    """Aggregate counts for a simulated trace."""

    total: int
    allowed: int
    denied: int
    rejection_rate: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions and aggregate statistics for a trace."""

    decisions: tuple[Decision, ...]
    stats: RejectionStats


def _check_positive(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a positive finite number")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be a positive finite number")
    return result


def _check_timestamp(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timestamp must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("timestamp must be a finite number")
    return result


class TokenBucket:
    """Token bucket limiter with explicit timestamps.

    The bucket starts full (``initial_tokens`` defaults to ``capacity``) and
    refills continuously at ``rate`` tokens per second, never exceeding
    ``capacity``.
    """

    def __init__(
        self,
        rate: float,
        capacity: float,
        initial_tokens: float | None = None,
    ) -> None:
        self.rate = _check_positive("rate", rate)
        self.capacity = _check_positive("capacity", capacity)
        if initial_tokens is None:
            self._tokens = self.capacity
        else:
            if isinstance(initial_tokens, bool) or not isinstance(
                initial_tokens, (int, float)
            ):
                raise ValueError("initial_tokens must be a finite number")
            tokens = float(initial_tokens)
            if not math.isfinite(tokens) or tokens < 0.0 or tokens > self.capacity:
                raise ValueError("initial_tokens must be within [0, capacity]")
            self._tokens = tokens
        self._last: float | None = None

    @property
    def tokens(self) -> float:
        """Tokens currently in the bucket as of the last processed request."""
        return self._tokens

    def request(self, timestamp: Timestamp, cost: float = 1.0) -> Decision:
        """Process one request of ``cost`` tokens at ``timestamp``."""
        t = _check_timestamp(timestamp)
        c = _check_positive("cost", cost)
        if c > self.capacity:
            raise ValueError("cost must not exceed capacity")
        if self._last is not None:
            if t < self._last:
                raise ValueError("timestamps must be non-decreasing")
            elapsed = t - self._last
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate)
        self._last = t

        if self._tokens >= c:
            self._tokens -= c
            return Decision(t, True, 0.0, self._tokens)
        retry_after = (c - self._tokens) / self.rate
        return Decision(t, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding window counter allowing ``limit`` requests per ``window_s``.

    Only accepted requests are stored.  A request at ``t`` is counted against
    the window ``(t - window_s, t]``.
    """

    def __init__(self, limit: int, window_s: float) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("limit must be a positive integer")
        self.limit = limit
        self.window_s = _check_positive("window_s", window_s)
        self._accepted: list[float] = []
        self._last: float | None = None

    def request(self, timestamp: Timestamp) -> Decision:
        """Process one request at ``timestamp``."""
        t = _check_timestamp(timestamp)
        if self._last is not None and t < self._last:
            raise ValueError("timestamps must be non-decreasing")
        self._last = t

        cutoff = t - self.window_s
        self._accepted = [ts for ts in self._accepted if ts > cutoff]
        count = len(self._accepted)
        if count < self.limit:
            self._accepted.append(t)
            return Decision(t, True, 0.0, float(self.limit - count - 1))
        # The request becomes admissible once the (count - limit + 1)-th
        # oldest accepted request leaves the window.
        expiring = self._accepted[count - self.limit]
        retry_after = expiring + self.window_s - t
        return Decision(t, False, retry_after, 0.0)


def simulate(
    limiter: Union[TokenBucket, SlidingWindowCounter],
    timestamps: Iterable[Timestamp],
) -> SimulationResult:
    """Replay a trace of request timestamps through ``limiter``.

    The whole trace is validated before any request is processed, so an
    invalid trace leaves the limiter untouched and raises ``ValueError``.
    Each request costs one unit (one token for ``TokenBucket``).
    """
    if not isinstance(limiter, (TokenBucket, SlidingWindowCounter)):
        raise ValueError("limiter must be a TokenBucket or SlidingWindowCounter")
    values = [_check_timestamp(ts) for ts in timestamps]
    for previous, current in zip(values, values[1:]):
        if current < previous:
            raise ValueError("timestamps must be non-decreasing")

    decisions = tuple(limiter.request(ts) for ts in values)
    total = len(decisions)
    allowed = sum(1 for d in decisions if d.allowed)
    denied = total - allowed
    rate = denied / total if total else 0.0
    return SimulationResult(
        decisions=decisions,
        stats=RejectionStats(total=total, allowed=allowed, denied=denied, rejection_rate=rate),
    )
