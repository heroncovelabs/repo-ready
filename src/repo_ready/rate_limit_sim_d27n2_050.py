"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven by explicit float timestamps (seconds)
supplied by the caller. Nothing reads the wall clock, so every run over the
same trace produces the same decisions.

* ``TokenBucket``: holds up to ``capacity`` tokens, refilled continuously at
  ``rate`` tokens per second. A request costing ``cost`` tokens is allowed when
  at least ``cost`` tokens are available, which lets a full bucket absorb a
  burst of up to ``capacity`` tokens.
* ``SlidingWindowCounter``: allows at most ``limit`` requests whose timestamps
  fall inside the trailing ``window_s`` seconds (``(t - window_s, t]``).

Traces are sequences of timestamps (or ``(timestamp, cost)`` pairs for the
token bucket). Timestamps must be finite, non-negative and non-decreasing;
anything else raises ``ValueError`` (fail-closed).

``simulate_token_bucket`` and ``simulate_sliding_window`` run a whole trace and
return a ``SimulationResult`` with per-request decisions and aggregate stats.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, Sequence, Tuple, Union

__all__ = [
    "Decision",
    "SimulationResult",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate_sliding_window",
    "simulate_token_bucket",
]


def _require_finite_positive(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return number


def _require_timestamp(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    number = float(value)
    if not math.isfinite(number) or number < 0.0:
        raise ValueError(f"{name} must be a finite non-negative number, got {value!r}")
    return number


def _require_capacity(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if value < 1:
        raise ValueError(f"{name} must be at least 1, got {value!r}")
    return value


@dataclass(frozen=True)
class Decision:
    """Outcome for one request in a simulated trace.

    ``retry_after_s`` is 0.0 for allowed requests. For denied requests it is the
    earliest delay (seconds after the request's timestamp) at which the same
    request would be allowed, assuming no other requests are admitted.
    ``remaining`` is the number of tokens (token bucket) or the number of free
    slots in the window (sliding window) left after the decision.
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions plus aggregate rejection statistics."""

    decisions: Tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float


def _summarise(decisions: Sequence[Decision]) -> SimulationResult:
    total = len(decisions)
    allowed = sum(1 for d in decisions if d.allowed)
    rejected = total - allowed
    rate = rejected / total if total else 0.0
    max_retry = max((d.retry_after_s for d in decisions if not d.allowed), default=0.0)
    return SimulationResult(
        decisions=tuple(decisions),
        total=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rate,
        max_retry_after_s=max_retry,
    )


class TokenBucket:
    """Token bucket refilled at ``rate`` tokens/second up to ``capacity``.

    The bucket starts full. Refill is computed exactly from the elapsed time
    between explicit timestamps, so ``refill precision`` is a pure function of
    the trace.
    """

    def __init__(self, rate: float, capacity: int) -> None:
        self.rate = _require_finite_positive("rate", rate)
        self.capacity = _require_capacity("capacity", capacity)
        self._tokens = float(capacity)
        self._last: float | None = None

    @property
    def tokens(self) -> float:
        """Tokens available as of the last processed timestamp."""
        return self._tokens

    def _refill(self, timestamp: float) -> None:
        if self._last is not None:
            if timestamp < self._last:
                raise ValueError(
                    f"timestamps must be non-decreasing: {timestamp!r} < {self._last!r}"
                )
            elapsed = timestamp - self._last
            self._tokens = min(
                float(self.capacity), self._tokens + elapsed * self.rate
            )
        self._last = timestamp

    def request(self, timestamp: float, cost: float = 1.0) -> Decision:
        """Process one request at ``timestamp`` costing ``cost`` tokens."""
        now = _require_timestamp("timestamp", timestamp)
        if self._last is not None and now < self._last:
            raise ValueError(
                f"timestamps must be non-decreasing: {now!r} < {self._last!r}"
            )
        need = _require_finite_positive("cost", cost)
        if need > self.capacity:
            raise ValueError(
                f"cost {cost!r} exceeds bucket capacity {self.capacity!r}"
            )
        self._refill(now)
        if self._tokens + 1e-12 >= need:
            self._tokens = max(0.0, self._tokens - need)
            return Decision(now, True, 0.0, self._tokens)
        wait = (need - self._tokens) / self.rate
        return Decision(now, False, wait, self._tokens)


class SlidingWindowCounter:
    """Allow at most ``limit`` requests in any trailing ``window_s`` seconds.

    A request at time ``t`` counts the previously admitted requests with
    timestamps in ``(t - window_s, t]``. Denied requests are not recorded.
    """

    def __init__(self, limit: int, window_s: float) -> None:
        self.limit = _require_capacity("limit", limit)
        self.window_s = _require_finite_positive("window_s", window_s)
        self._admitted: list[float] = []
        # Last timestamp seen, including refused requests, so that any
        # decrease in the trace is rejected.
        self._last: float | None = None

    def _evict(self, now: float) -> None:
        cutoff = now - self.window_s
        self._admitted = [t for t in self._admitted if t > cutoff]

    def request(self, timestamp: float) -> Decision:
        """Process one request at ``timestamp``."""
        now = _require_timestamp("timestamp", timestamp)
        if self._last is not None and now < self._last:
            raise ValueError(
                f"timestamps must be non-decreasing: {now!r} < {self._last!r}"
            )
        self._last = now
        self._evict(now)
        in_window = len(self._admitted)
        if in_window < self.limit:
            self._admitted.append(now)
            return Decision(now, True, 0.0, float(self.limit - in_window - 1))
        # The request becomes admissible once the oldest in-window admission
        # leaves the window: that happens at oldest + window_s.
        oldest = self._admitted[0]
        wait = max(0.0, oldest + self.window_s - now)
        return Decision(now, False, wait, 0.0)


def _check_trace(trace: Iterable[float]) -> list[float]:
    stamps = list(trace)
    previous: float | None = None
    for raw in stamps:
        value = _require_timestamp("trace timestamp", raw)
        if previous is not None and value < previous:
            raise ValueError(
                f"trace timestamps must be non-decreasing: {value!r} < {previous!r}"
            )
        previous = value
    return stamps


def simulate_token_bucket(
    trace: Iterable[Union[float, Tuple[float, float]]],
    rate: float,
    capacity: int,
) -> SimulationResult:
    """Run a token bucket over ``trace``.

    Each element is either a timestamp (cost 1 token) or a ``(timestamp, cost)``
    pair. The bucket starts full.
    """
    bucket = TokenBucket(rate, capacity)
    items = list(trace)
    decisions = []
    for item in items:
        if isinstance(item, tuple):
            if len(item) != 2:
                raise ValueError(f"trace entries must be timestamps or (timestamp, cost) pairs, got {item!r}")
            timestamp, cost = item
        else:
            timestamp, cost = item, 1.0
        decisions.append(bucket.request(timestamp, cost))
    return _summarise(decisions)


def simulate_sliding_window(
    trace: Iterable[float],
    limit: int,
    window_s: float,
) -> SimulationResult:
    """Run a sliding-window counter over ``trace`` of request timestamps."""
    counter = SlidingWindowCounter(limit, window_s)
    stamps = _check_trace(trace)
    return _summarise([counter.request(t) for t in stamps])
