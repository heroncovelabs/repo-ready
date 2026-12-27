"""Deterministic rate-limit simulators for API quotas.

Two limiters are provided, both driven by explicit float timestamps in
seconds (no wall-clock calls, stdlib only):

* ``TokenBucket(rate, capacity)`` refills ``rate`` tokens per second up to
  ``capacity`` and starts full unless ``initial_tokens`` is given.
* ``SlidingWindowCounter(limit, window_s)`` keeps two fixed windows.  The
  estimate is ``previous * (1 - elapsed / window_s) + current``, where
  ``previous`` and ``current`` are the admitted costs of the previous and the
  current fixed window and ``elapsed`` is the time since the current window
  started.

Arithmetic is exact: every float input is read through its shortest decimal
representation (``0.1`` means exactly one tenth) and computed with
``fractions.Fraction``.  Consequently ten refills of ``0.1`` at rate ``1``
yield exactly one token, and a request retried after exactly
``retry_after_s`` (computed as ``timestamp + retry_after_s`` in float
arithmetic) is admitted.  A denied request always gets a strictly positive
``retry_after_s`` unless the request can never be admitted (``cost`` above
the capacity or limit), in which case it is ``math.inf``.

``simulate`` replays a trace of request timestamps and returns per-request
decisions plus aggregate rejection statistics.  Invalid parameters, invalid
timestamps and non-monotonic traces raise ``ValueError``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Union

Number = Union[int, float]

_MAX_NUDGE_STEPS = 64


def _exact(value: object, name: str) -> Fraction:
    """Return the exact value of a finite real number, read as decimal."""
    if isinstance(value, bool) or not isinstance(value, (int, float, Fraction)):
        raise ValueError(f"{name} must be a finite real number")
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{name} must be a finite real number")
        return Fraction(repr(value))
    return Fraction(value)


def _positive(value: object, name: str) -> Fraction:
    exact = _exact(value, name)
    if exact <= 0:
        raise ValueError(f"{name} must be positive")
    return exact


def _timestamp(value: object, name: str = "timestamp") -> Fraction:
    exact = _exact(value, name)
    if exact < 0:
        raise ValueError(f"{name} must be non-negative")
    return exact


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``remaining`` is the quota left after the decision: tokens for a token
    bucket, or ``limit - estimate`` for a sliding window counter.
    """

    timestamp: float
    cost: float
    allowed: bool
    retry_after_s: float
    remaining: float


@dataclass(frozen=True)
class RejectionStats:
    total: int
    allowed: int
    denied: int
    rejection_rate: float


@dataclass(frozen=True)
class SimulationResult:
    decisions: tuple[Decision, ...]
    stats: RejectionStats


def _float_retry(start: float, needed: Fraction, admits_at) -> float:
    """Smallest float retry delay ``r`` such that ``start + r`` is admitted.

    ``needed`` is the exact time still required.  The delay is rounded up and
    then nudged in timestamp ulps so that ``start + r`` in float arithmetic is
    admitted by ``admits_at``.
    """
    r = float(needed)
    s = start + r
    steps = 0
    while not admits_at(s) and steps < _MAX_NUDGE_STEPS:
        s = math.nextafter(s, math.inf)
        steps += 1
    r = s - start
    if r <= 0.0:
        r = math.nextafter(0.0, math.inf)
    return r


class TokenBucket:
    """Token bucket with explicit timestamps.

    Requests must arrive with non-decreasing timestamps not earlier than
    ``start_time``.
    """

    def __init__(
        self,
        rate: Number,
        capacity: Number,
        initial_tokens: Number | None = None,
        start_time: Number = 0.0,
    ) -> None:
        self._rate = _positive(rate, "rate")
        self._capacity = _positive(capacity, "capacity")
        if initial_tokens is None:
            self._tokens = self._capacity
        else:
            tokens = _exact(initial_tokens, "initial_tokens")
            if tokens < 0 or tokens > self._capacity:
                raise ValueError("initial_tokens must be within [0, capacity]")
            self._tokens = tokens
        self._last = _timestamp(start_time, "start_time")

    def _tokens_at(self, t: Fraction) -> Fraction:
        return min(self._capacity, self._tokens + (t - self._last) * self._rate)

    def allow(self, timestamp: Number, cost: Number = 1.0) -> Decision:
        """Process one request at ``timestamp`` costing ``cost`` tokens."""
        t = _timestamp(timestamp)
        if t < self._last:
            raise ValueError("timestamp must be non-decreasing")
        c = _positive(cost, "cost")
        tokens = self._tokens_at(t)
        self._tokens = tokens
        self._last = t

        if tokens >= c:
            self._tokens = tokens - c
            return Decision(
                timestamp=float(timestamp),
                cost=float(cost),
                allowed=True,
                retry_after_s=0.0,
                remaining=float(self._tokens),
            )

        if c > self._capacity:
            retry = math.inf
        else:
            needed = (c - tokens) / self._rate
            start = float(timestamp)

            def admits_at(s: float) -> bool:
                return self._tokens_at(_timestamp(s)) >= c

            retry = _float_retry(start, needed, admits_at)
        return Decision(
            timestamp=float(timestamp),
            cost=float(cost),
            allowed=False,
            retry_after_s=retry,
            remaining=float(tokens),
        )


class SlidingWindowCounter:
    """Sliding-window counter over two fixed windows.

    At most ``limit`` cost units are admitted within any sliding window of
    ``window_s`` seconds, as estimated by the two-fixed-window approximation.
    """

    def __init__(
        self,
        limit: Number,
        window_s: Number,
        start_time: Number = 0.0,
    ) -> None:
        self._limit = _positive(limit, "limit")
        self._window = _positive(window_s, "window_s")
        self._last = _timestamp(start_time, "start_time")
        self._index = self._last // self._window
        self._prev = Fraction(0)
        self._curr = Fraction(0)

    def _counts_at(self, t: Fraction) -> tuple[Fraction, Fraction, int]:
        """Return (previous, current, window index) as seen at time ``t``."""
        index = t // self._window
        if index == self._index:
            return self._prev, self._curr, self._index
        if index == self._index + 1:
            return self._curr, Fraction(0), int(index)
        return Fraction(0), Fraction(0), int(index)

    def _estimate(self, t: Fraction, prev: Fraction, curr: Fraction, index: int) -> Fraction:
        elapsed = t - index * self._window
        return prev * (1 - elapsed / self._window) + curr

    def _wait_exact(self, t: Fraction, cost: Fraction) -> Fraction:
        """Exact time needed from ``t`` until ``cost`` is admissible."""
        prev, curr, index = self._counts_at(t)
        index_start = index * self._window
        elapsed = t - index_start
        slack = self._limit - cost - curr
        if slack >= 0:
            # Within the current window the estimate only decreases; it
            # reaches ``curr`` at the window end.  Admissible once
            # prev * (1 - e / W) <= slack.
            if prev <= slack:
                return Fraction(0)
            if slack > 0:
                e_star = self._window * (1 - slack / prev)
                return e_star - elapsed
        # Wait for the next window, where the old current count becomes prev.
        next_start = index_start + self._window
        if self._limit - cost < 0:
            return Fraction(-1)  # never admissible
        if curr <= self._limit - cost:
            return next_start - t
        e_next = self._window * (1 - (self._limit - cost) / curr)
        return next_start + e_next - t

    def allow(self, timestamp: Number, cost: Number = 1.0) -> Decision:
        """Process one request at ``timestamp`` costing ``cost`` units."""
        t = _timestamp(timestamp)
        if t < self._last:
            raise ValueError("timestamp must be non-decreasing")
        c = _positive(cost, "cost")
        prev, curr, index = self._counts_at(t)
        self._prev, self._curr, self._index = prev, curr, index
        self._last = t

        estimate = self._estimate(t, prev, curr, index)
        if estimate + c <= self._limit:
            self._curr = curr + c
            remaining = self._limit - self._estimate(t, prev, self._curr, index)
            return Decision(
                timestamp=float(timestamp),
                cost=float(cost),
                allowed=True,
                retry_after_s=0.0,
                remaining=float(remaining),
            )

        remaining = self._limit - estimate
        wait = self._wait_exact(t, c)
        if wait < 0:
            retry = math.inf
        else:
            start = float(timestamp)

            def admits_at(s: float) -> bool:
                ts = _timestamp(s)
                p, cu, ix = self._counts_at(ts)
                return self._estimate(ts, p, cu, ix) + c <= self._limit

            retry = _float_retry(start, wait, admits_at)
        return Decision(
            timestamp=float(timestamp),
            cost=float(cost),
            allowed=False,
            retry_after_s=retry,
            remaining=float(max(remaining, Fraction(0))),
        )


def simulate(
    limiter: Union[TokenBucket, SlidingWindowCounter],
    timestamps: Iterable[Number],
    costs: Sequence[Number] | None = None,
) -> SimulationResult:
    """Replay a request trace through ``limiter``.

    ``timestamps`` must be non-decreasing.  ``costs``, when given, must match
    the trace length; otherwise every request costs one unit.  The limiter
    state is advanced by the replay.
    """
    times = list(timestamps)
    if costs is None:
        cost_list: list[Number] = [1.0] * len(times)
    else:
        cost_list = list(costs)
        if len(cost_list) != len(times):
            raise ValueError("costs must match timestamps in length")

    previous: Fraction | None = None
    for raw in times:
        t = _timestamp(raw)
        if previous is not None and t < previous:
            raise ValueError("trace timestamps must be non-decreasing")
        previous = t

    decisions = tuple(
        limiter.allow(ts, cost) for ts, cost in zip(times, cost_list)
    )
    total = len(decisions)
    denied = sum(1 for d in decisions if not d.allowed)
    allowed = total - denied
    stats = RejectionStats(
        total=total,
        allowed=allowed,
        denied=denied,
        rejection_rate=(denied / total) if total else 0.0,
    )
    return SimulationResult(decisions=decisions, stats=stats)
