"""Deterministic token-bucket and fixed-window rate limiter evaluators.

Pure standard library and integer arithmetic only, so every evaluation is
reproducible.  Time is an injected non-negative integer (for example epoch
seconds or milliseconds); nothing reads a clock.

Token bucket (:func:`evaluate_token_bucket`): a bucket holds up to
``capacity`` tokens and gains ``refill_amount`` tokens every
``refill_interval`` time units.  A request of ``cost`` tokens is allowed when
enough tokens are available, and they are then consumed.

Fixed window (:func:`evaluate_fixed_window`): time is split into windows of
``window`` units aligned to zero (``[0, window)``, ``[window, 2 * window)``,
...).  At most ``limit`` cost units are allowed per window.

Each evaluator takes the previous state (``None`` for a fresh limiter) and
returns a decision carrying the new state, so callers persist state however
they like.  The ``replay_*`` helpers evaluate a batch of request timestamps in
chronological order, whatever order they are given in.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "FixedWindowConfig",
    "FixedWindowDecision",
    "FixedWindowState",
    "TokenBucketConfig",
    "TokenBucketDecision",
    "TokenBucketState",
    "evaluate_fixed_window",
    "evaluate_token_bucket",
    "replay_fixed_window",
    "replay_token_bucket",
]


def _require_int(name: str, value: object, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


@dataclass(frozen=True)
class TokenBucketConfig:
    capacity: int
    refill_amount: int
    refill_interval: int

    def __post_init__(self) -> None:
        _require_int("capacity", self.capacity, minimum=1)
        _require_int("refill_amount", self.refill_amount, minimum=1)
        _require_int("refill_interval", self.refill_interval, minimum=1)


@dataclass(frozen=True)
class TokenBucketState:
    tokens: int
    last_refill: int

    def __post_init__(self) -> None:
        _require_int("tokens", self.tokens, minimum=0)
        _require_int("last_refill", self.last_refill, minimum=0)


@dataclass(frozen=True)
class TokenBucketDecision:
    at: int
    allowed: bool
    remaining: int
    retry_after: int
    state: TokenBucketState


@dataclass(frozen=True)
class FixedWindowConfig:
    limit: int
    window: int

    def __post_init__(self) -> None:
        _require_int("limit", self.limit, minimum=1)
        _require_int("window", self.window, minimum=1)


@dataclass(frozen=True)
class FixedWindowState:
    window_start: int
    count: int

    def __post_init__(self) -> None:
        _require_int("window_start", self.window_start, minimum=0)
        _require_int("count", self.count, minimum=0)


@dataclass(frozen=True)
class FixedWindowDecision:
    at: int
    allowed: bool
    remaining: int
    retry_after: int
    state: FixedWindowState


def _check_cost(cost: object, maximum: int, limit_name: str) -> int:
    cost = _require_int("cost", cost, minimum=1)
    if cost > maximum:
        raise ValueError(f"cost {cost} exceeds {limit_name} {maximum}")
    return cost


def _refill(config: TokenBucketConfig, state: TokenBucketState, now: int) -> TokenBucketState:
    if now < state.last_refill:
        raise ValueError(f"now {now} is before last_refill {state.last_refill}")
    intervals = (now - state.last_refill) // config.refill_interval
    tokens = state.tokens + intervals * config.refill_amount
    if tokens >= config.capacity:
        return TokenBucketState(tokens=config.capacity, last_refill=now)
    return TokenBucketState(
        tokens=tokens,
        last_refill=state.last_refill + intervals * config.refill_interval,
    )


def evaluate_token_bucket(
    config: TokenBucketConfig,
    state: TokenBucketState | None,
    now: int,
    *,
    cost: int = 1,
) -> TokenBucketDecision:
    """Refill the bucket up to ``now`` and try to consume ``cost`` tokens.

    ``state=None`` starts with a full bucket.  ``retry_after`` is ``0`` when
    allowed, otherwise the time until enough tokens will have been refilled.
    """
    _require_int("now", now, minimum=0)
    _check_cost(cost, config.capacity, "capacity")
    if state is None:
        state = TokenBucketState(tokens=config.capacity, last_refill=now)
    elif state.tokens > config.capacity:
        raise ValueError(f"tokens {state.tokens} exceed capacity {config.capacity}")

    current = _refill(config, state, now)
    if current.tokens >= cost:
        consumed = TokenBucketState(tokens=current.tokens - cost, last_refill=current.last_refill)
        return TokenBucketDecision(
            at=now, allowed=True, remaining=consumed.tokens, retry_after=0, state=consumed
        )

    missing = cost - current.tokens
    intervals_needed = -(-missing // config.refill_amount)
    retry_after = current.last_refill + intervals_needed * config.refill_interval - now
    return TokenBucketDecision(
        at=now, allowed=False, remaining=current.tokens, retry_after=retry_after, state=current
    )


def evaluate_fixed_window(
    config: FixedWindowConfig,
    state: FixedWindowState | None,
    now: int,
    *,
    cost: int = 1,
) -> FixedWindowDecision:
    """Count ``cost`` against the window containing ``now`` if it fits.

    ``state=None`` starts with an empty window.  ``retry_after`` is ``0`` when
    allowed, otherwise the time until the next window opens.
    """
    _require_int("now", now, minimum=0)
    _check_cost(cost, config.limit, "limit")
    window_start = now - now % config.window
    if state is not None:
        if state.window_start % config.window:
            raise ValueError(
                f"window_start {state.window_start} is not aligned to window {config.window}"
            )
        if state.count > config.limit:
            raise ValueError(f"count {state.count} exceeds limit {config.limit}")
        if window_start < state.window_start:
            raise ValueError(f"now {now} is before window_start {state.window_start}")

    count = state.count if state is not None and state.window_start == window_start else 0
    if count + cost <= config.limit:
        updated = FixedWindowState(window_start=window_start, count=count + cost)
        return FixedWindowDecision(
            at=now,
            allowed=True,
            remaining=config.limit - updated.count,
            retry_after=0,
            state=updated,
        )

    current = FixedWindowState(window_start=window_start, count=count)
    return FixedWindowDecision(
        at=now,
        allowed=False,
        remaining=config.limit - count,
        retry_after=window_start + config.window - now,
        state=current,
    )


def _chronological(timestamps: Iterable[int]) -> list[int]:
    ordered = list(timestamps)
    for value in ordered:
        _require_int("timestamp", value, minimum=0)
    return sorted(ordered)


def replay_token_bucket(
    config: TokenBucketConfig,
    timestamps: Iterable[int],
    *,
    cost: int = 1,
    state: TokenBucketState | None = None,
) -> list[TokenBucketDecision]:
    """Evaluate requests at ``timestamps`` in chronological order."""
    decisions: list[TokenBucketDecision] = []
    for now in _chronological(timestamps):
        decision = evaluate_token_bucket(config, state, now, cost=cost)
        decisions.append(decision)
        state = decision.state
    return decisions


def replay_fixed_window(
    config: FixedWindowConfig,
    timestamps: Iterable[int],
    *,
    cost: int = 1,
    state: FixedWindowState | None = None,
) -> list[FixedWindowDecision]:
    """Evaluate requests at ``timestamps`` in chronological order."""
    decisions: list[FixedWindowDecision] = []
    for now in _chronological(timestamps):
        decision = evaluate_fixed_window(config, state, now, cost=cost)
        decisions.append(decision)
        state = decision.state
    return decisions
