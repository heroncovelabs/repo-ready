"""Deterministic rate-limit simulators: token bucket and sliding-window counter.

All time is supplied explicitly as float timestamps in seconds; nothing reads
the wall clock. Arithmetic is exact: each float input is interpreted via its
shortest round-trip decimal representation (``repr``) and evaluated with
``fractions.Fraction``, so e.g. ten refills of 0.1 tokens yield exactly one
token and a request retried after ``retry_after_s`` is admitted.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Iterable, Tuple, Union

__all__ = [
    "Decision",
    "SimulationStats",
    "SimulationResult",
    "TokenBucket",
    "SlidingWindowCounter",
    "simulate_trace",
]

TraceItem = Union[float, Tuple[float, float]]


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _exact(value: float) -> Fraction:
    """Exact value of a finite number as written in its shortest decimal form."""
    if isinstance(value, int):
        return Fraction(value)
    return Fraction(repr(float(value)))


def _finite(name: str, value: object) -> float:
    if not _is_number(value) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    return value


def _positive(name: str, value: object) -> float:
    _finite(name, value)
    if value <= 0:
        raise ValueError(f"{name} must be > 0, got {value!r}")
    return value


def _timestamp(value: object, previous: Fraction | None) -> Fraction:
    _finite("timestamp", value)
    exact = _exact(value)
    if previous is not None and exact < previous:
        raise ValueError(
            f"timestamps must be monotonic: {value!r} precedes last timestamp"
        )
    return exact


def _cost(value: object, maximum: Fraction) -> Fraction:
    _positive("cost", value)
    exact = _exact(value)
    if exact > maximum:
        raise ValueError(f"cost {value!r} exceeds maximum {float(maximum)!r}")
    return exact


def _retry_after(now: float, target: Fraction) -> float:
    """Smallest float wait (found by bumping ulps) so that ``now + wait`` reaches ``target``.

    Guarantees a denied request is never told to wait 0.0 seconds and that a
    caller who retries at ``now + retry_after_s`` (in float arithmetic) is admitted.
    """
    wait = float(target - _exact(now))
    if wait <= 0.0:
        wait = math.ulp(0.0)
    for _ in range(10_000):
        if _exact(now + wait) >= target:
            return wait
        wait += math.ulp(now + wait)
    raise ValueError("unable to compute retry_after_s")  # pragma: no cover


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request."""

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


class TokenBucket:
    """Token bucket: holds up to ``capacity`` tokens, refilled at ``rate`` tokens/second.

    The bucket starts full at the first request's timestamp.
    """

    def __init__(self, rate: float, capacity: float) -> None:
        self.rate = _positive("rate", rate)
        self.capacity = _positive("capacity", capacity)
        self._rate = _exact(self.rate)
        self._capacity = _exact(self.capacity)
        self._tokens: Fraction | None = None
        self._last: Fraction | None = None

    def allow(self, timestamp: float, cost: float = 1) -> Decision:
        now = _timestamp(timestamp, self._last)
        cost_exact = _cost(cost, self._capacity)
        if self._last is None:
            self._tokens = self._capacity
        else:
            refilled = self._tokens + (now - self._last) * self._rate
            self._tokens = min(self._capacity, refilled)
        self._last = now

        if self._tokens >= cost_exact:
            self._tokens -= cost_exact
            return Decision(timestamp, True, 0.0, float(self._tokens))

        # Denied requests do not consume tokens.
        ready_at = self._last + (cost_exact - self._tokens) / self._rate
        wait = _retry_after(timestamp, ready_at)
        return Decision(timestamp, False, wait, float(self._tokens))


class SlidingWindowCounter:
    """Sliding-window counter over two fixed windows of ``window_s`` seconds.

    Estimate = previous_count * overlap + current_count, where ``overlap`` is the
    share of the previous window that still lies within the sliding window.
    A request of ``cost`` is admitted while ``estimate + cost <= limit``.
    """

    def __init__(self, limit: int, window_s: float) -> None:
        if not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0:
            raise ValueError(f"limit must be a positive int, got {limit!r}")
        self.limit = limit
        self.window_s = _positive("window_s", window_s)
        self._window = _exact(self.window_s)
        self._limit = Fraction(limit)
        self._index: int | None = None
        self._prev = Fraction(0)
        self._cur = Fraction(0)
        self._last: Fraction | None = None

    def _start(self, index: int) -> Fraction:
        return index * self._window

    def _advance(self, index: int) -> None:
        if self._index is None:
            self._index = index
            return
        if index == self._index:
            return
        self._prev = self._cur if index == self._index + 1 else Fraction(0)
        self._cur = Fraction(0)
        self._index = index

    def _estimate(self, now: Fraction) -> Fraction:
        elapsed = now - self._start(self._index)
        return self._prev * (1 - elapsed / self._window) + self._cur

    def allow(self, timestamp: float, cost: float = 1) -> Decision:
        now = _timestamp(timestamp, self._last)
        cost_exact = _cost(cost, self._limit)
        self._last = now
        self._advance(math.floor(now / self._window))

        estimate = self._estimate(now)
        if estimate + cost_exact <= self._limit:
            self._cur += cost_exact
            after = self._estimate(now)
            return Decision(timestamp, True, 0.0, float(max(Fraction(0), self._limit - after)))

        ready_at = self._earliest_admission(now, cost_exact)
        wait = _retry_after(timestamp, ready_at)
        return Decision(timestamp, False, wait, float(max(Fraction(0), self._limit - estimate)))

    def _earliest_admission(self, now: Fraction, cost: Fraction) -> Fraction:
        """Earliest exact time >= now at which the request fits the limit.

        Denied requests change no state, so the windows are fixed: the current
        window, then the next one (where the current count becomes "previous"),
        then the one after (where nothing is left to count).
        """
        for offset in (0, 1):
            k = self._index + offset
            prev = self._prev if offset == 0 else self._cur
            cur = self._cur if offset == 0 else Fraction(0)
            need = self._limit - cur - cost
            if need < 0:
                continue
            start = self._start(k)
            if prev <= need:
                return max(now, start)
            # estimate(s) = prev * (1 - s / W) + cur <= limit - cost  <=>  s >= W * (1 - need / prev)
            return max(now, start + self._window * (1 - need / prev))
        return max(now, self._start(self._index + 2))


@dataclass(frozen=True)
class SimulationStats:
    total: int
    allowed: int
    denied: int
    rejection_rate: float


@dataclass(frozen=True)
class SimulationResult:
    decisions: Tuple[Decision, ...]
    stats: SimulationStats


def simulate_trace(limiter: Union[TokenBucket, SlidingWindowCounter],
                   trace: Iterable[TraceItem]) -> SimulationResult:
    """Replay a trace of request timestamps through ``limiter``.

    Each item is either a timestamp (cost 1) or a ``(timestamp, cost)`` pair.
    Timestamps must be non-decreasing; violations raise ValueError.
    """
    decisions = []
    previous: Fraction | None = None
    for item in trace:
        if isinstance(item, tuple):
            if len(item) != 2:
                raise ValueError(f"trace item must be timestamp or (timestamp, cost), got {item!r}")
            timestamp, cost = item
        else:
            timestamp, cost = item, 1
        previous = _timestamp(timestamp, previous)
        decisions.append(limiter.allow(timestamp, cost))

    total = len(decisions)
    allowed = sum(1 for d in decisions if d.allowed)
    denied = total - allowed
    rate = denied / total if total else 0.0
    stats = SimulationStats(total=total, allowed=allowed, denied=denied, rejection_rate=rate)
    return SimulationResult(decisions=tuple(decisions), stats=stats)
