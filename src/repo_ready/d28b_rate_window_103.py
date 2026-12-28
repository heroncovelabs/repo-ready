"""Deterministic token-bucket and fixed-window rate limiter evaluators (d28b-103).

Pure standard library. All time values are injected numbers (seconds); no clock
is read. Invalid input raises ``ValueError`` (or ``TypeError`` for wrong types).
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "TokenBucketState",
    "TokenBucketDecision",
    "WindowState",
    "WindowDecision",
    "evaluate_token_bucket",
    "evaluate_fixed_window",
    "replay_token_bucket",
    "replay_fixed_window",
]


def _num(value: object, name: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    v = float(value)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite")
    if v < 0 or (positive and v == 0):
        raise ValueError(f"{name} must be {'positive' if positive else 'non-negative'}")
    return v


@dataclass(frozen=True)
class TokenBucketState:
    capacity: float
    refill_per_s: float
    tokens: float
    updated_at: float

    def __post_init__(self) -> None:
        cap = _num(self.capacity, "capacity", positive=True)
        _num(self.refill_per_s, "refill_per_s")
        tok = _num(self.tokens, "tokens")
        _num(self.updated_at, "updated_at")
        if tok > cap:
            raise ValueError("tokens must not exceed capacity")


@dataclass(frozen=True)
class TokenBucketDecision:
    allowed: bool
    state: TokenBucketState
    retry_after_s: float


@dataclass(frozen=True)
class WindowState:
    limit: int
    window_s: float
    window_start: float
    count: int

    def __post_init__(self) -> None:
        for n, v in (("limit", self.limit), ("count", self.count)):
            if isinstance(v, bool) or not isinstance(v, int):
                raise TypeError(f"{n} must be an integer")
        if self.limit <= 0:
            raise ValueError("limit must be positive")
        if self.count < 0:
            raise ValueError("count must be non-negative")
        if self.count > self.limit:
            raise ValueError("count must not exceed limit")
        _num(self.window_s, "window_s", positive=True)
        _num(self.window_start, "window_start")


@dataclass(frozen=True)
class WindowDecision:
    allowed: bool
    state: WindowState
    retry_after_s: float


def evaluate_token_bucket(
    state: TokenBucketState, *, now: float, cost: float = 1.0
) -> TokenBucketDecision:
    """Refill the bucket up to ``now`` and try to take ``cost`` tokens."""
    if not isinstance(state, TokenBucketState):
        raise TypeError("state must be a TokenBucketState")
    now_v = _num(now, "now")
    cost_v = _num(cost, "cost", positive=True)
    if now_v < state.updated_at:
        raise ValueError("now must not be before updated_at")
    if cost_v > state.capacity:
        raise ValueError("cost must not exceed capacity")
    tokens = min(
        state.capacity, state.tokens + (now_v - state.updated_at) * state.refill_per_s
    )
    if tokens >= cost_v:
        new = TokenBucketState(state.capacity, state.refill_per_s, tokens - cost_v, now_v)
        return TokenBucketDecision(True, new, 0.0)
    new = TokenBucketState(state.capacity, state.refill_per_s, tokens, now_v)
    if state.refill_per_s == 0:
        retry = math.inf
    else:
        retry = (cost_v - tokens) / state.refill_per_s
    return TokenBucketDecision(False, new, retry)


def evaluate_fixed_window(state: WindowState, *, now: float, cost: int = 1) -> WindowDecision:
    """Advance the fixed window to ``now`` and try to consume ``cost`` slots."""
    if not isinstance(state, WindowState):
        raise TypeError("state must be a WindowState")
    now_v = _num(now, "now")
    if isinstance(cost, bool) or not isinstance(cost, int):
        raise TypeError("cost must be an integer")
    if cost <= 0:
        raise ValueError("cost must be positive")
    if cost > state.limit:
        raise ValueError("cost must not exceed limit")
    if now_v < state.window_start:
        raise ValueError("now must not be before window_start")
    start = state.window_start
    count = state.count
    if now_v >= start + state.window_s:
        start += math.floor((now_v - start) / state.window_s) * state.window_s
        count = 0
    if count + cost <= state.limit:
        return WindowDecision(
            True, WindowState(state.limit, state.window_s, start, count + cost), 0.0
        )
    retry = max(0.0, start + state.window_s - now_v)
    return WindowDecision(False, WindowState(state.limit, state.window_s, start, count), retry)


def replay_token_bucket(
    initial: TokenBucketState, times: Iterable[float]
) -> list[TokenBucketDecision]:
    """Evaluate one-token requests at the given times, sorted ascending."""
    ordered = sorted(_num(t, "time") for t in times)
    out: list[TokenBucketDecision] = []
    state = initial
    for t in ordered:
        d = evaluate_token_bucket(state, now=t)
        out.append(d)
        state = d.state
    return out


def replay_fixed_window(initial: WindowState, times: Iterable[float]) -> list[WindowDecision]:
    """Evaluate one-slot requests at the given times, sorted ascending."""
    ordered = sorted(_num(t, "time") for t in times)
    out: list[WindowDecision] = []
    state = initial
    for t in ordered:
        d = evaluate_fixed_window(state, now=t)
        out.append(d)
        state = d.state
    return out
