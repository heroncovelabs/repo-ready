"""Deterministic token-bucket and fixed-window rate limiter evaluators (d28b-043).

Pure standard library. Time is always injected; nothing reads a clock.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "TokenBucketState",
    "TokenBucketResult",
    "FixedWindowState",
    "FixedWindowResult",
    "evaluate_token_bucket",
    "evaluate_fixed_window",
    "replay_token_bucket",
    "replay_fixed_window",
]


def _num(name: str, value: object, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if value < 0 or (positive and value == 0):
        raise ValueError(f"{name} must be {'positive' if positive else 'non-negative'}")
    return float(value)


def _int(name: str, value: object, *, positive: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if value < 0 or (positive and value == 0):
        raise ValueError(f"{name} must be {'positive' if positive else 'non-negative'}")
    return value


@dataclass(frozen=True)
class TokenBucketState:
    tokens: float
    updated_at: float


@dataclass(frozen=True)
class TokenBucketResult:
    allowed: bool
    state: TokenBucketState
    retry_after: float


@dataclass(frozen=True)
class FixedWindowState:
    window_start: float
    count: int


@dataclass(frozen=True)
class FixedWindowResult:
    allowed: bool
    state: FixedWindowState
    remaining: int
    retry_after: float


def evaluate_token_bucket(
    state: TokenBucketState | None,
    *,
    now: float,
    capacity: float,
    refill_per_s: float,
    cost: float = 1,
) -> TokenBucketResult:
    """Refill the bucket up to ``now`` and try to consume ``cost`` tokens."""
    cap = _num("capacity", capacity, positive=True)
    rate = _num("refill_per_s", refill_per_s, positive=True)
    c = _num("cost", cost, positive=True)
    t = _num("now", now)
    if c > cap:
        raise ValueError("cost must not exceed capacity")
    if state is None:
        tokens, last = cap, t
    else:
        if not isinstance(state, TokenBucketState):
            raise ValueError("state must be a TokenBucketState or None")
        tokens = _num("tokens", state.tokens)
        last = _num("updated_at", state.updated_at)
        if tokens > cap:
            raise ValueError("tokens must not exceed capacity")
        if t < last:
            raise ValueError("now must not be before updated_at")
        tokens = min(cap, tokens + (t - last) * rate)
    if tokens >= c:
        return TokenBucketResult(True, TokenBucketState(tokens - c, t), 0.0)
    return TokenBucketResult(False, TokenBucketState(tokens, t), (c - tokens) / rate)


def evaluate_fixed_window(
    state: FixedWindowState | None,
    *,
    now: float,
    limit: int,
    window_s: float,
    cost: int = 1,
) -> FixedWindowResult:
    """Count ``cost`` hits in the fixed window containing ``now``."""
    lim = _int("limit", limit, positive=True)
    win = _num("window_s", window_s, positive=True)
    c = _int("cost", cost, positive=True)
    t = _num("now", now)
    if c > lim:
        raise ValueError("cost must not exceed limit")
    start = math.floor(t / win) * win
    count = 0
    if state is not None:
        if not isinstance(state, FixedWindowState):
            raise ValueError("state must be a FixedWindowState or None")
        s_start = _num("window_start", state.window_start)
        s_count = _int("count", state.count)
        if s_count > lim:
            raise ValueError("count must not exceed limit")
        if t < s_start:
            raise ValueError("now must not be before window_start")
        if t < s_start + win:
            start, count = s_start, s_count
    retry = start + win - t
    if count + c <= lim:
        count += c
        return FixedWindowResult(True, FixedWindowState(start, count), lim - count, 0.0)
    return FixedWindowResult(False, FixedWindowState(start, count), lim - count, retry)


def replay_token_bucket(
    times: Iterable[float], *, capacity: float, refill_per_s: float, cost: float = 1
) -> list[bool]:
    """Replay request times in order; return allow/deny decisions."""
    state: TokenBucketState | None = None
    out: list[bool] = []
    for t in times:
        r = evaluate_token_bucket(
            state, now=t, capacity=capacity, refill_per_s=refill_per_s, cost=cost
        )
        state = r.state
        out.append(r.allowed)
    return out


def replay_fixed_window(
    times: Iterable[float], *, limit: int, window_s: float, cost: int = 1
) -> list[bool]:
    """Replay request times in order; return allow/deny decisions."""
    state: FixedWindowState | None = None
    out: list[bool] = []
    for t in times:
        r = evaluate_fixed_window(state, now=t, limit=limit, window_s=window_s, cost=cost)
        state = r.state
        out.append(r.allowed)
    return out
