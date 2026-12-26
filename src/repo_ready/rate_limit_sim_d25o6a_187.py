"""Deterministic rate-limit simulators: token bucket and sliding-window counter.

Pure standard library.  Time is always supplied explicitly as a finite float
timestamp in seconds; nothing reads the wall clock.

Timestamps, rates and windows are read as their shortest decimal ``repr``
(so ``0.1`` means exactly one tenth) and all bookkeeping uses
:class:`fractions.Fraction`.  Ten refills of ``0.1`` at one token per second
therefore yield exactly one whole token, and a request that returns after
exactly ``retry_after_s`` is admitted.

``retry_after_s`` is verified against the limiter's own decision at
``timestamp + retry_after_s`` (computed as a plain float sum, as a caller
would), and nudged up by ULPs if rounding left it short.  A denied request
therefore never reports ``0.0``.

Example::

    bucket = TokenBucket(rate_per_s=2.0, capacity=5)
    result = simulate(bucket, [0.0] * 6 + [0.5])
    result.stats.denied  # 1
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Callable, Iterable, Union

__all__ = [
    "Decision",
    "SimulationResult",
    "SimulationStats",
    "SlidingWindowCounter",
    "TokenBucket",
    "simulate",
]

_MAX_NUDGE_STEPS = 10_000

Number = Union[int, float]


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


def _real(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} is out of float range") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return result


def _positive(name: str, value: object) -> float:
    result = _real(name, value)
    if result <= 0.0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return result


def _non_negative(name: str, value: object) -> float:
    result = _real(name, value)
    if result < 0.0:
        raise ValueError(f"{name} must be non-negative, got {value!r}")
    return result


def _exact(value: float) -> Fraction:
    """Exact rational for the shortest decimal repr of a finite float."""
    return Fraction(repr(float(value)))


def _timestamp(value: object) -> float:
    return _real("timestamp", value)


def _check_order(previous: float | None, timestamp: float) -> None:
    if previous is not None and timestamp < previous:
        raise ValueError(
            f"timestamps must be monotonic: {timestamp!r} follows {previous!r}"
        )


def _retry_after(
    timestamp: float,
    wait: float,
    admitted_at_time: Callable[[float], bool],
) -> float:
    """Smallest retry delay (> 0) whose caller-side sum is admitted.

    Starts at ``timestamp + wait`` and steps the absolute target by ULPs, so
    the check runs on ``timestamp + delay`` exactly as a caller computes it.
    """
    target = timestamp + wait
    for _ in range(_MAX_NUDGE_STEPS):
        delay = target - timestamp
        if admitted_at_time(timestamp + delay):
            return delay
        target = math.nextafter(target, math.inf)
    raise RuntimeError("could not compute a consistent retry_after_s")


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Decision:
    """Outcome of one request at ``timestamp``.

    ``retry_after_s`` is ``0.0`` for admitted requests and the delay after
    which a retry at ``timestamp + retry_after_s`` is admitted otherwise.
    ``remaining`` is the post-decision headroom (tokens for a token bucket,
    estimated requests left in the window for a sliding-window counter).
    """

    timestamp: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class SimulationStats:
    total: int
    allowed: int
    denied: int
    rejection_rate: float


@dataclass(frozen=True)
class SimulationResult:
    decisions: tuple[Decision, ...]
    stats: SimulationStats


# ---------------------------------------------------------------------------
# Token bucket
# ---------------------------------------------------------------------------


class TokenBucket:
    """Token bucket refilling at ``rate_per_s`` up to ``capacity`` tokens.

    The bucket starts full unless ``initial_tokens`` is given, at clock origin
    ``start_s`` (default 0.0).  Each admitted request consumes one token.  ``capacity`` must be at least one token so
    that a full bucket can admit a request.
    """

    def __init__(
        self,
        rate_per_s: Number,
        capacity: Number,
        initial_tokens: Number | None = None,
        start_s: Number = 0.0,
    ) -> None:
        self._rate = _exact(_positive("rate_per_s", rate_per_s))
        cap = _positive("capacity", capacity)
        if cap < 1.0:
            raise ValueError(f"capacity must be at least 1 token, got {capacity!r}")
        self._cap = _exact(cap)
        if initial_tokens is None:
            start = self._cap
        else:
            init = _non_negative("initial_tokens", initial_tokens)
            if init > cap:
                raise ValueError("initial_tokens must not exceed capacity")
            start = _exact(init)
        self._tokens: Fraction = start
        origin = _timestamp(start_s)
        self._last: Fraction = _exact(origin)
        self._last_ts: float | None = origin

    @property
    def rate_per_s(self) -> float:
        return float(self._rate)

    @property
    def capacity(self) -> float:
        return float(self._cap)

    def _level(self, now: Fraction) -> Fraction:
        refilled = self._tokens + (now - self._last) * self._rate
        return min(self._cap, refilled)

    def offer(self, timestamp: Number) -> Decision:
        """Process one request at ``timestamp`` (monotonic, finite seconds)."""
        ts = _timestamp(timestamp)
        _check_order(self._last_ts, ts)
        now = _exact(ts)
        level = self._level(now)
        if level >= 1:
            allowed = True
            retry = 0.0
            level -= 1
        else:
            allowed = False
            wait = float((1 - level) / self._rate)
            retry = _retry_after(
                ts,
                wait,
                lambda t: min(self._cap, level + (_exact(t) - now) * self._rate) >= 1,
            )
        self._tokens = level
        self._last = now
        self._last_ts = ts
        return Decision(ts, allowed, retry, float(level))


# ---------------------------------------------------------------------------
# Sliding-window counter
# ---------------------------------------------------------------------------


class SlidingWindowCounter:
    """Sliding-window counter over two fixed windows of ``window_s`` seconds.

    The estimate at time ``t`` is ``previous * (1 - elapsed) + current``,
    where ``elapsed`` is the fraction of the current window already past and
    ``previous``/``current`` are the requests admitted in the previous and
    current fixed windows.  A request is admitted while the estimate plus one
    stays within ``limit``.
    """

    def __init__(self, limit: int, window_s: Number) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError(f"limit must be an integer, got {limit!r}")
        if limit < 1:
            raise ValueError(f"limit must be positive, got {limit!r}")
        self._limit = limit
        self._window_f = _positive("window_s", window_s)
        self._window = _exact(self._window_f)
        self._index: int | None = None
        self._prev = 0
        self._curr = 0
        self._last_ts: float | None = None

    @property
    def limit(self) -> int:
        return self._limit

    @property
    def window_s(self) -> float:
        return self._window_f

    def _window_of(self, now: Fraction) -> int:
        return math.floor(now / self._window)

    def _estimate(self, now: Fraction) -> Fraction:
        """Estimate at ``now`` from the stored state, without mutating it."""
        if self._index is None:
            return Fraction(0)
        w = self._window_of(now)
        elapsed = now / self._window - w  # fraction of window w
        if w == self._index:
            return self._prev * (1 - elapsed) + self._curr
        if w == self._index + 1:
            return Fraction(self._curr) * (1 - elapsed)
        return Fraction(0)

    def _roll(self, now: Fraction) -> None:
        w = self._window_of(now)
        if self._index is None:
            self._index = w
            self._prev = 0
            self._curr = 0
        elif w > self._index:
            self._prev = self._curr if w == self._index + 1 else 0
            self._curr = 0
            self._index = w

    def _earliest_admit(self, now: Fraction) -> Fraction:
        """Earliest exact time >= ``now`` at which a request is admitted."""
        assert self._index is not None
        base = self._index
        now_e = now / self._window - base  # elapsed fraction in base window
        for k in range(3):
            if k == 0:
                prev, curr, start_e = self._prev, self._curr, now_e
            elif k == 1:
                prev, curr, start_e = self._curr, 0, Fraction(0)
            else:
                prev, curr, start_e = 0, 0, Fraction(0)
            if curr + 1 > self._limit:
                continue
            if prev == 0:
                candidate = start_e
            else:
                threshold = 1 - Fraction(self._limit - curr - 1, prev)
                candidate = max(start_e, threshold)
            if candidate < 1:
                return (base + k + candidate) * self._window
        raise RuntimeError("sliding window never admits; invariant violated")

    def offer(self, timestamp: Number) -> Decision:
        """Process one request at ``timestamp`` (monotonic, finite seconds)."""
        ts = _timestamp(timestamp)
        _check_order(self._last_ts, ts)
        now = _exact(ts)
        self._roll(now)
        estimate = self._estimate(now)
        if estimate + 1 <= self._limit:
            self._curr += 1
            allowed = True
            retry = 0.0
            estimate = self._estimate(now)
        else:
            allowed = False
            wait = float(self._earliest_admit(now) - now)
            retry = _retry_after(
                ts,
                wait,
                lambda t: self._estimate(_exact(t)) + 1 <= self._limit,
            )
        self._last_ts = ts
        remaining = max(Fraction(0), self._limit - estimate)
        return Decision(ts, allowed, retry, float(remaining))


# ---------------------------------------------------------------------------
# Trace simulation
# ---------------------------------------------------------------------------


def simulate(
    limiter: Union[TokenBucket, SlidingWindowCounter],
    timestamps: Iterable[Number],
) -> SimulationResult:
    """Replay a request trace through ``limiter`` and collect statistics.

    The whole trace is validated before any request is processed: every
    timestamp must be finite and the sequence must be non-decreasing (and not
    earlier than requests the limiter has already seen).
    """
    trace = [_timestamp(t) for t in timestamps]
    previous = limiter._last_ts  # noqa: SLF001 - same package
    for ts in trace:
        _check_order(previous, ts)
        previous = ts

    decisions = tuple(limiter.offer(ts) for ts in trace)
    allowed = sum(1 for d in decisions if d.allowed)
    total = len(decisions)
    denied = total - allowed
    rate = denied / total if total else 0.0
    stats = SimulationStats(
        total=total, allowed=allowed, denied=denied, rejection_rate=rate
    )
    return SimulationResult(decisions=decisions, stats=stats)
