"""Deterministic token-bucket and fixed-window rate limiter evaluators (d28b-183).

Pure standard library.  Time is always injected; nothing reads a clock.
Invalid input raises ``ValueError`` (or ``TypeError`` for wrong types).
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "TokenBucketDecision",
    "FixedWindowDecision",
    "evaluate_token_bucket",
    "evaluate_fixed_window",
    "evaluate_token_bucket_sequence",
]


def _number(name: str, value: object, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if value < 0 or (positive and value == 0):
        raise ValueError(f"{name} must be {'positive' if positive else 'non-negative'}")
    return float(value)


def _count(name: str, value: object, *, positive: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < 0 or (positive and value == 0):
        raise ValueError(f"{name} must be {'positive' if positive else 'non-negative'}")
    return value


@dataclass(frozen=True)
class TokenBucketDecision:
    allowed: bool
    tokens: float  # tokens left after the decision
    updated_at: float  # timestamp the returned state refers to
    retry_after_s: float  # 0.0 when allowed


@dataclass(frozen=True)
class FixedWindowDecision:
    allowed: bool
    window_start: float
    count: int  # requests counted in the window after the decision
    remaining: int
    retry_after_s: float  # 0.0 when allowed


def evaluate_token_bucket(
    *,
    capacity: float,
    refill_per_s: float,
    tokens: float,
    updated_at: float,
    now: float,
    cost: float = 1,
) -> TokenBucketDecision:
    """Refill the bucket up to ``now`` and try to take ``cost`` tokens."""
    cap = _number("capacity", capacity, positive=True)
    rate = _number("refill_per_s", refill_per_s)
    have = _number("tokens", tokens)
    last = _number("updated_at", updated_at)
    at = _number("now", now)
    price = _number("cost", cost, positive=True)
    if have > cap:
        raise ValueError("tokens must not exceed capacity")
    if at < last:
        raise ValueError("now must not be before updated_at")
    if price > cap:
        raise ValueError("cost must not exceed capacity")
    available = min(cap, have + (at - last) * rate)
    if available >= price:
        return TokenBucketDecision(True, available - price, at, 0.0)
    if rate == 0:
        retry = math.inf
    else:
        retry = (price - available) / rate
    return TokenBucketDecision(False, available, at, retry)


def evaluate_token_bucket_sequence(
    *,
    capacity: float,
    refill_per_s: float,
    timestamps: Iterable[float],
    start_tokens: float | None = None,
    start_at: float = 0,
    cost: float = 1,
) -> list[TokenBucketDecision]:
    """Evaluate requests in the given order; timestamps must not decrease."""
    tokens = capacity if start_tokens is None else start_tokens
    updated = start_at
    out: list[TokenBucketDecision] = []
    for ts in timestamps:
        d = evaluate_token_bucket(
            capacity=capacity,
            refill_per_s=refill_per_s,
            tokens=tokens,
            updated_at=updated,
            now=ts,
            cost=cost,
        )
        out.append(d)
        tokens, updated = d.tokens, d.updated_at
    return out


def evaluate_fixed_window(
    *,
    limit: int,
    window_s: float,
    window_start: float,
    count: int,
    now: float,
    cost: int = 1,
) -> FixedWindowDecision:
    """Count ``cost`` requests in the fixed window containing ``now``.

    If ``now`` is at or after ``window_start + window_s`` the window rolls to
    the aligned window (``window_start + k * window_s``) containing ``now``.
    """
    lim = _count("limit", limit, positive=True)
    size = _number("window_s", window_s, positive=True)
    start = _number("window_start", window_start)
    used = _count("count", count)
    at = _number("now", now)
    price = _count("cost", cost, positive=True)
    if at < start:
        raise ValueError("now must not be before window_start")
    if used > lim:
        raise ValueError("count must not exceed limit")
    if price > lim:
        raise ValueError("cost must not exceed limit")
    if at >= start + size:
        start = start + math.floor((at - start) / size) * size
        used = 0
    if used + price <= lim:
        used += price
        return FixedWindowDecision(True, start, used, lim - used, 0.0)
    return FixedWindowDecision(False, start, used, lim - used, start + size - at)
