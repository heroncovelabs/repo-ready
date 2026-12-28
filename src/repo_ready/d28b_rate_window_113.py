"""Deterministic token-bucket and fixed-window rate limiter evaluators (d28b-113).

Pure functions over immutable state; the caller supplies ``now``.  All inputs
are validated strictly (bools, NaN, infinities and wrong types raise
``ValueError``).  Only the standard library is used.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, List, Tuple

__all__ = [
    "FixedWindowConfig",
    "FixedWindowState",
    "FixedWindowDecision",
    "TokenBucketConfig",
    "TokenBucketState",
    "TokenBucketDecision",
    "evaluate_fixed_window",
    "evaluate_fixed_window_events",
    "evaluate_token_bucket",
    "evaluate_token_bucket_events",
]


def _number(value: object, name: str, *, minimum: float = 0.0, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if positive and value <= 0:
        raise ValueError(f"{name} must be positive")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value


def _count(value: object, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value


@dataclass(frozen=True)
class TokenBucketConfig:
    capacity: float
    refill_per_s: float

    def __post_init__(self) -> None:
        _number(self.capacity, "capacity", positive=True)
        _number(self.refill_per_s, "refill_per_s", positive=True)


@dataclass(frozen=True)
class TokenBucketState:
    tokens: float
    updated_at: float

    def __post_init__(self) -> None:
        _number(self.tokens, "tokens")
        _number(self.updated_at, "updated_at", minimum=-math.inf)


@dataclass(frozen=True)
class TokenBucketDecision:
    allowed: bool
    remaining: float
    retry_after_s: float
    state: TokenBucketState


def evaluate_token_bucket(
    config: TokenBucketConfig,
    state: TokenBucketState,
    now: float,
    cost: float = 1,
) -> TokenBucketDecision:
    """Refill the bucket up to ``now`` and try to consume ``cost`` tokens."""
    if not isinstance(config, TokenBucketConfig):
        raise ValueError("config must be a TokenBucketConfig")
    if not isinstance(state, TokenBucketState):
        raise ValueError("state must be a TokenBucketState")
    _number(now, "now", minimum=-math.inf)
    _number(cost, "cost", positive=True)
    if cost > config.capacity:
        raise ValueError("cost must not exceed capacity")
    if state.tokens > config.capacity:
        raise ValueError("state tokens exceed capacity")
    if now < state.updated_at:
        raise ValueError("now must not be before state.updated_at")
    tokens = min(config.capacity, state.tokens + (now - state.updated_at) * config.refill_per_s)
    if tokens >= cost:
        tokens -= cost
        return TokenBucketDecision(True, tokens, 0.0, TokenBucketState(tokens, now))
    retry = (cost - tokens) / config.refill_per_s
    return TokenBucketDecision(False, tokens, retry, TokenBucketState(tokens, now))


def evaluate_token_bucket_events(
    config: TokenBucketConfig,
    state: TokenBucketState,
    timestamps: Iterable[float],
    cost: float = 1,
) -> Tuple[List[bool], TokenBucketState]:
    """Evaluate requests in timestamp order (stable sort); decisions follow that order."""
    ordered = sorted(_number(t, "timestamp", minimum=-math.inf) for t in timestamps)
    results: List[bool] = []
    for ts in ordered:
        decision = evaluate_token_bucket(config, state, ts, cost)
        results.append(decision.allowed)
        state = decision.state
    return results, state


@dataclass(frozen=True)
class FixedWindowConfig:
    limit: int
    window_s: float

    def __post_init__(self) -> None:
        _count(self.limit, "limit", minimum=1)
        _number(self.window_s, "window_s", positive=True)


@dataclass(frozen=True)
class FixedWindowState:
    window_start: float
    count: int

    def __post_init__(self) -> None:
        _number(self.window_start, "window_start", minimum=-math.inf)
        _count(self.count, "count")


@dataclass(frozen=True)
class FixedWindowDecision:
    allowed: bool
    remaining: int
    retry_after_s: float
    state: FixedWindowState


def evaluate_fixed_window(
    config: FixedWindowConfig,
    state: FixedWindowState,
    now: float,
    cost: int = 1,
) -> FixedWindowDecision:
    """Roll the window forward to ``now`` and try to consume ``cost`` units."""
    if not isinstance(config, FixedWindowConfig):
        raise ValueError("config must be a FixedWindowConfig")
    if not isinstance(state, FixedWindowState):
        raise ValueError("state must be a FixedWindowState")
    _number(now, "now", minimum=-math.inf)
    _count(cost, "cost", minimum=1)
    if cost > config.limit:
        raise ValueError("cost must not exceed limit")
    if state.count > config.limit:
        raise ValueError("state count exceeds limit")
    if now < state.window_start:
        raise ValueError("now must not be before state.window_start")
    start, count = state.window_start, state.count
    if now - start >= config.window_s:
        start = start + math.floor((now - start) / config.window_s) * config.window_s
        count = 0
    if count + cost <= config.limit:
        new = FixedWindowState(start, count + cost)
        return FixedWindowDecision(True, config.limit - new.count, 0.0, new)
    retry = start + config.window_s - now
    return FixedWindowDecision(
        False, config.limit - count, retry, FixedWindowState(start, count)
    )


def evaluate_fixed_window_events(
    config: FixedWindowConfig,
    state: FixedWindowState,
    timestamps: Iterable[float],
    cost: int = 1,
) -> Tuple[List[bool], FixedWindowState]:
    """Evaluate requests in timestamp order (stable sort); decisions follow that order."""
    ordered = sorted(_number(t, "timestamp", minimum=-math.inf) for t in timestamps)
    results: List[bool] = []
    for ts in ordered:
        decision = evaluate_fixed_window(config, state, ts, cost)
        results.append(decision.allowed)
        state = decision.state
    return results, state
