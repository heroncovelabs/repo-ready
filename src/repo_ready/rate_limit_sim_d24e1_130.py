"""Deterministic rate-limit simulators for API quotas.

Pure standard library.  Two limiters are provided, both driven by explicit
float timestamps supplied by the caller (no wall-clock calls):

- :class:`TokenBucket`: holds up to ``capacity`` tokens, refilled continuously
  at ``rate`` tokens per second.  A request costs one token.  A full bucket
  absorbs a burst of up to ``capacity`` requests at once.
- :class:`SlidingWindowCounter`: allows at most ``limit`` requests in any
  window of ``window_s`` seconds, counting requests that were allowed.

Each limiter's :meth:`offer` returns a :class:`Decision` with the allow/deny
verdict, ``retry_after_s`` (0.0 when allowed, otherwise the seconds until the
next request would be allowed) and the ``remaining`` quota after the call.

:func:`simulate` replays a bursty trace of timestamps through a limiter and
returns a :class:`SimulationResult` with per-request decisions and aggregate
rejection statistics.

Timestamps must be finite, non-negative floats that never decrease; a
violation raises :class:`ValueError` (fail-closed).
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

__all__ = [
    "Decision",
    "SimulationResult",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate",
]

# Tolerance for float rounding when comparing token counts against 1.0.
_EPS = 1e-12


@dataclass(frozen=True)
class Decision:
    """Outcome of one request at time ``t``."""

    t: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationResult:
    """Per-request decisions plus aggregate rejection statistics."""

    decisions: tuple[Decision, ...]
    total: int
    allowed: int
    rejected: int
    rejection_rate: float
    max_retry_after_s: float
    stats: dict[str, float] = field(default_factory=dict)


def _check_positive(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a positive number, got {value!r}")
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return number


def _check_timestamp(value: object, name: str = "timestamp") -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite float, got {value!r}")
    number = float(value)
    if not math.isfinite(number) or number < 0.0:
        raise ValueError(f"{name} must be a finite non-negative float, got {value!r}")
    return number


class _Clock:
    """Tracks the last timestamp seen so that time never runs backwards."""

    def __init__(self) -> None:
        self._last: float | None = None

    def advance(self, t: object) -> float:
        now = _check_timestamp(t, "t")
        if self._last is not None and now < self._last:
            raise ValueError(
                f"timestamps must be monotonic: {now!r} is before {self._last!r}"
            )
        self._last = now
        return now


class TokenBucket:
    """Token bucket with continuous refill.

    ``capacity`` is the maximum number of tokens (and the initial fill, so an
    idle client can burst up to ``capacity`` requests immediately).  ``rate``
    is the refill speed in tokens per second.  Each allowed request costs one
    token.  A denied request costs nothing; ``retry_after_s`` is the time
    until the bucket holds one full token again.
    """

    def __init__(self, rate: float, capacity: float, start: float = 0.0) -> None:
        self.rate = _check_positive(rate, "rate")
        self.capacity = _check_positive(capacity, "capacity")
        self._tokens = self.capacity
        self._clock = _Clock()
        self._clock.advance(start)
        self._updated = float(start)

    @property
    def tokens(self) -> float:
        """Tokens available as of the last processed timestamp."""
        return self._tokens

    def _refill(self, now: float) -> None:
        elapsed = now - self._updated
        if elapsed > 0.0:
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate)
        self._updated = now

    def offer(self, t: float) -> Decision:
        """Process one request arriving at time ``t``."""
        now = self._clock.advance(t)
        self._refill(now)
        if self._tokens + _EPS >= 1.0:
            self._tokens = max(0.0, self._tokens - 1.0)
            return Decision(now, True, 0.0, _round(self._tokens))
        retry = (1.0 - self._tokens) / self.rate
        return Decision(now, False, _round(retry), _round(self._tokens))


class SlidingWindowCounter:
    """Allow at most ``limit`` allowed requests in any ``window_s`` window.

    A request at time ``t`` is allowed when fewer than ``limit`` allowed
    requests fall in the half-open interval ``(t - window_s, t]``.  When it is
    denied, ``retry_after_s`` is the time until the oldest of those requests
    leaves the window.
    """

    def __init__(self, limit: int, window_s: float, start: float = 0.0) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError(f"limit must be a positive integer, got {limit!r}")
        if limit <= 0:
            raise ValueError(f"limit must be a positive integer, got {limit!r}")
        self.limit = limit
        self.window_s = _check_positive(window_s, "window_s")
        self._allowed: deque[float] = deque()
        self._clock = _Clock()
        self._clock.advance(start)

    def _evict(self, now: float) -> None:
        cutoff = now - self.window_s
        while self._allowed and self._allowed[0] <= cutoff:
            self._allowed.popleft()

    def offer(self, t: float) -> Decision:
        """Process one request arriving at time ``t``."""
        now = self._clock.advance(t)
        self._evict(now)
        if len(self._allowed) < self.limit:
            self._allowed.append(now)
            remaining = self.limit - len(self._allowed)
            return Decision(now, True, 0.0, float(remaining))
        retry = self._allowed[0] + self.window_s - now
        remaining = self.limit - len(self._allowed)
        return Decision(now, False, _round(max(0.0, retry)), float(remaining))


def _round(value: float) -> float:
    """Round away float noise so results are stable across platforms."""
    return round(value, 9)


def simulate(
    limiter: TokenBucket | SlidingWindowCounter, trace: Iterable[float]
) -> SimulationResult:
    """Replay ``trace`` (request timestamps) through ``limiter``.

    Timestamps must be finite, non-negative and non-decreasing; an empty trace
    yields an empty result with a rejection rate of 0.0.
    """
    decisions: list[Decision] = []
    for t in trace:
        decisions.append(limiter.offer(t))
    return _summarise(decisions)


def _summarise(decisions: Sequence[Decision]) -> SimulationResult:
    total = len(decisions)
    allowed = sum(1 for d in decisions if d.allowed)
    rejected = total - allowed
    rate = rejected / total if total else 0.0
    max_retry = max((d.retry_after_s for d in decisions), default=0.0)
    return SimulationResult(
        decisions=tuple(decisions),
        total=total,
        allowed=allowed,
        rejected=rejected,
        rejection_rate=rate,
        max_retry_after_s=max_retry,
        stats={"allowed": float(allowed), "rejected": float(rejected)},
    )
