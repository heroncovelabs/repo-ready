"""Deterministic rate-limit simulators for API quotas.

Pure standard library.  Both limiters are driven by explicit float timestamps
in seconds; no wall-clock is ever read, so every run is reproducible.

- :class:`TokenBucket` refills ``rate`` tokens per second up to ``capacity``
  and admits a request of ``cost`` tokens when enough tokens are available.
  A full bucket absorbs a burst of up to ``capacity`` requests at once.
- :class:`SlidingWindowCounter` admits at most ``limit`` requests whose
  timestamps fall within the last ``window_s`` seconds (half-open window
  ``(t - window_s, t]``).

Each ``try_acquire`` call returns a :class:`Decision` with the allow/deny
outcome, ``retry_after_s`` (seconds until the request would be admitted,
``0.0`` when allowed) and the ``remaining`` quota after the call.

:func:`simulate_token_bucket` and :func:`simulate_sliding_window` replay a
trace of timestamps and return a :class:`SimulationResult` with per-request
decisions and aggregate rejection statistics.  Invalid parameters and
non-monotonic or non-finite timestamps raise :class:`ValueError`.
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
    "simulate_sliding_window",
    "simulate_token_bucket",
]


@dataclass(frozen=True)
class Decision:
    """Outcome of one request: ``allowed``, ``retry_after_s`` and ``remaining``."""

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions plus aggregate counts for a replayed trace."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    denied: int
    rejection_rate: float


def _positive_finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return number


def _timestamp(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"timestamp must be a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"timestamp must be finite, got {value!r}")
    return number


def _check_order(now: float, last: float | None) -> None:
    if last is not None and now < last:
        raise ValueError(f"timestamps must be non-decreasing: {now} < {last}")


def _cost(value: object, capacity: float) -> float:
    cost = _positive_finite(value, "cost")
    if cost > capacity:
        raise ValueError(f"cost {cost} exceeds capacity {capacity}; it can never be admitted")
    return cost


class TokenBucket:
    """Token bucket with continuous refill, driven by explicit timestamps.

    The bucket starts full unless ``initial_tokens`` is given.  The first call
    to :meth:`try_acquire` anchors the clock at its timestamp.
    """

    def __init__(self, rate: float, capacity: float, initial_tokens: float | None = None) -> None:
        self.rate = _positive_finite(rate, "rate")
        self.capacity = _positive_finite(capacity, "capacity")
        if initial_tokens is None:
            self._tokens = self.capacity
        else:
            if isinstance(initial_tokens, bool) or not isinstance(initial_tokens, (int, float)):
                raise ValueError(f"initial_tokens must be a number, got {initial_tokens!r}")
            tokens = float(initial_tokens)
            if not math.isfinite(tokens) or tokens < 0.0 or tokens > self.capacity:
                raise ValueError(
                    f"initial_tokens must be within [0, capacity={self.capacity}], got {initial_tokens!r}"
                )
            self._tokens = tokens
        self._last: float | None = None

    @property
    def tokens(self) -> float:
        """Tokens currently stored, as of the last processed timestamp."""
        return self._tokens

    def _refill(self, now: float) -> None:
        _check_order(now, self._last)
        if self._last is not None:
            elapsed = now - self._last
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate)
        self._last = now

    def try_acquire(self, now: object, cost: object = 1.0) -> Decision:
        """Refill up to ``now`` then admit or deny a request costing ``cost``."""
        timestamp = _timestamp(now)
        _check_order(timestamp, self._last)
        request_cost = _cost(cost, self.capacity)
        self._refill(timestamp)
        if self._tokens + 1e-12 >= request_cost:
            self._tokens = max(0.0, self._tokens - request_cost)
            return Decision(timestamp, True, 0.0, self._tokens)
        retry_after = (request_cost - self._tokens) / self.rate
        return Decision(timestamp, False, retry_after, self._tokens)


class SlidingWindowCounter:
    """Sliding-window counter admitting at most ``limit`` requests per window.

    A request at time ``t`` is counted against earlier admitted requests whose
    timestamps are strictly greater than ``t - window_s``.  Denied requests are
    not recorded.
    """

    def __init__(self, limit: int, window_s: float) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError(f"limit must be an integer, got {limit!r}")
        if limit <= 0:
            raise ValueError(f"limit must be a positive integer, got {limit!r}")
        self.limit = limit
        self.window_s = _positive_finite(window_s, "window_s")
        self._admitted: deque[float] = deque()
        self._last: float | None = None

    def _evict(self, now: float) -> None:
        _check_order(now, self._last)
        self._last = now
        horizon = now - self.window_s
        while self._admitted and self._admitted[0] <= horizon:
            self._admitted.popleft()

    def try_acquire(self, now: object) -> Decision:
        """Admit or deny a request at ``now`` against the trailing window."""
        timestamp = _timestamp(now)
        self._evict(timestamp)
        if len(self._admitted) < self.limit:
            self._admitted.append(timestamp)
            remaining = float(self.limit - len(self._admitted))
            return Decision(timestamp, True, 0.0, remaining)
        retry_after = self._admitted[0] + self.window_s - timestamp
        return Decision(timestamp, False, max(0.0, retry_after), 0.0)


def _summarise(decisions: list[Decision]) -> SimulationResult:
    total = len(decisions)
    allowed = sum(1 for d in decisions if d.allowed)
    denied = total - allowed
    rate = denied / total if total else 0.0
    return SimulationResult(
        decisions=tuple(decisions),
        total=total,
        allowed=allowed,
        denied=denied,
        rejection_rate=rate,
    )


def _materialise(trace: Iterable[object]) -> list[float]:
    timestamps = [_timestamp(t) for t in trace]
    for previous, current in zip(timestamps, timestamps[1:]):
        _check_order(current, previous)
    return timestamps


def simulate_token_bucket(
    trace: Iterable[object],
    *,
    rate: float,
    capacity: float,
    cost: float = 1.0,
    initial_tokens: float | None = None,
) -> SimulationResult:
    """Replay ``trace`` (timestamps in seconds) through a token bucket.

    The whole trace is validated before any request is processed, so a
    malformed or non-monotonic trace raises :class:`ValueError` without
    partial results.
    """
    timestamps = _materialise(trace)
    bucket = TokenBucket(rate, capacity, initial_tokens)
    decisions = [bucket.try_acquire(t, cost) for t in timestamps]
    return _summarise(decisions)


def simulate_sliding_window(
    trace: Iterable[object],
    *,
    limit: int,
    window_s: float,
) -> SimulationResult:
    """Replay ``trace`` (timestamps in seconds) through a sliding-window counter.

    The whole trace is validated before any request is processed.
    """
    timestamps = _materialise(trace)
    counter = SlidingWindowCounter(limit, window_s)
    decisions = [counter.try_acquire(t) for t in timestamps]
    return _summarise(decisions)
