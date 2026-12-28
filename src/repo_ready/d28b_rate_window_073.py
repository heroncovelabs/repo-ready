"""Deterministic token-bucket and fixed-window rate limiter state evaluators.

Both algorithms are pure functions over immutable state: they take the
previous state, the current time and a cost, and return a decision together
with the next state.  Nothing reads a clock, so identical inputs always give
identical outputs.

Times are integer milliseconds and must be non-negative and non-decreasing
across calls for the same state.  Token-bucket levels are exact
:class:`fractions.Fraction` values, so partial refills never accumulate
rounding error.  Only the standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

__all__ = [
    "FixedWindowConfig",
    "FixedWindowDecision",
    "FixedWindowState",
    "TokenBucketConfig",
    "TokenBucketDecision",
    "TokenBucketState",
    "evaluate_fixed_window",
    "evaluate_token_bucket",
    "initial_fixed_window_state",
    "initial_token_bucket_state",
]


def _require_int(name: str, value: object, minimum: int) -> int:
    if type(value) is not int:  # rejects bool, float, str, None
        raise ValueError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _require_time(name: str, value: object) -> int:
    return _require_int(name, value, 0)


def _require_cost(cost: object, capacity: int) -> int:
    cost = _require_int("cost", cost, 1)
    if cost > capacity:
        raise ValueError(f"cost {cost} exceeds capacity {capacity}; it can never be allowed")
    return cost


@dataclass(frozen=True)
class TokenBucketConfig:
    """Bucket size and refill rate: ``refill_tokens`` every ``refill_period_ms``."""

    capacity: int
    refill_tokens: int
    refill_period_ms: int

    def __post_init__(self) -> None:
        _require_int("capacity", self.capacity, 1)
        _require_int("refill_tokens", self.refill_tokens, 1)
        _require_int("refill_period_ms", self.refill_period_ms, 1)


@dataclass(frozen=True)
class TokenBucketState:
    """Token level after the last evaluation, and the time it was computed at."""

    tokens: Fraction
    updated_at_ms: int

    def __post_init__(self) -> None:
        if not isinstance(self.tokens, Fraction):
            raise ValueError(f"tokens must be a Fraction, got {type(self.tokens).__name__}")
        if self.tokens < 0:
            raise ValueError(f"tokens must be >= 0, got {self.tokens}")
        _require_time("updated_at_ms", self.updated_at_ms)


@dataclass(frozen=True)
class TokenBucketDecision:
    """Result of one token-bucket evaluation.

    ``retry_after_ms`` is 0 when allowed, otherwise the smallest whole number
    of milliseconds after which the same cost would be allowed.
    """

    allowed: bool
    state: TokenBucketState
    retry_after_ms: int


def initial_token_bucket_state(config: TokenBucketConfig, now_ms: int) -> TokenBucketState:
    """Return a full bucket last updated at ``now_ms``."""
    _require_time("now_ms", now_ms)
    return TokenBucketState(tokens=Fraction(config.capacity), updated_at_ms=now_ms)


def evaluate_token_bucket(
    config: TokenBucketConfig,
    state: TokenBucketState,
    now_ms: int,
    cost: int = 1,
) -> TokenBucketDecision:
    """Refill the bucket up to ``now_ms`` and try to take ``cost`` tokens.

    Denied requests do not consume tokens, but the refill up to ``now_ms`` is
    still recorded in the returned state.
    """
    if not isinstance(config, TokenBucketConfig):
        raise ValueError("config must be a TokenBucketConfig")
    if not isinstance(state, TokenBucketState):
        raise ValueError("state must be a TokenBucketState")
    _require_time("now_ms", now_ms)
    if now_ms < state.updated_at_ms:
        raise ValueError(
            f"now_ms {now_ms} is earlier than state.updated_at_ms {state.updated_at_ms}"
        )
    cost = _require_cost(cost, config.capacity)

    elapsed = now_ms - state.updated_at_ms
    refill = Fraction(elapsed * config.refill_tokens, config.refill_period_ms)
    tokens = min(Fraction(config.capacity), state.tokens + refill)

    if tokens >= cost:
        next_state = TokenBucketState(tokens=tokens - cost, updated_at_ms=now_ms)
        return TokenBucketDecision(allowed=True, state=next_state, retry_after_ms=0)

    deficit = cost - tokens
    # Ceiling division of deficit * period / refill_tokens, done exactly.
    numerator = deficit * config.refill_period_ms / config.refill_tokens
    retry_after = -(-numerator.numerator // numerator.denominator)
    next_state = TokenBucketState(tokens=tokens, updated_at_ms=now_ms)
    return TokenBucketDecision(allowed=False, state=next_state, retry_after_ms=int(retry_after))


@dataclass(frozen=True)
class FixedWindowConfig:
    """At most ``limit`` cost units per aligned window of ``window_ms``."""

    limit: int
    window_ms: int

    def __post_init__(self) -> None:
        _require_int("limit", self.limit, 1)
        _require_int("window_ms", self.window_ms, 1)


@dataclass(frozen=True)
class FixedWindowState:
    """Start of the current window (a multiple of ``window_ms``) and units used in it."""

    window_start_ms: int
    count: int

    def __post_init__(self) -> None:
        _require_time("window_start_ms", self.window_start_ms)
        _require_int("count", self.count, 0)


@dataclass(frozen=True)
class FixedWindowDecision:
    """Result of one fixed-window evaluation.

    ``remaining`` is the budget left in the current window after this call.
    ``retry_after_ms`` is 0 when allowed, otherwise the time until the next
    window starts.
    """

    allowed: bool
    state: FixedWindowState
    remaining: int
    retry_after_ms: int


def _window_start(config: FixedWindowConfig, now_ms: int) -> int:
    return now_ms - (now_ms % config.window_ms)


def initial_fixed_window_state(config: FixedWindowConfig, now_ms: int) -> FixedWindowState:
    """Return an empty state for the window containing ``now_ms``."""
    if not isinstance(config, FixedWindowConfig):
        raise ValueError("config must be a FixedWindowConfig")
    _require_time("now_ms", now_ms)
    return FixedWindowState(window_start_ms=_window_start(config, now_ms), count=0)


def evaluate_fixed_window(
    config: FixedWindowConfig,
    state: FixedWindowState,
    now_ms: int,
    cost: int = 1,
) -> FixedWindowDecision:
    """Count ``cost`` units against the window containing ``now_ms``.

    A state whose window has ended is reset to an empty window.  Denied
    requests do not increment the count.
    """
    if not isinstance(config, FixedWindowConfig):
        raise ValueError("config must be a FixedWindowConfig")
    if not isinstance(state, FixedWindowState):
        raise ValueError("state must be a FixedWindowState")
    _require_time("now_ms", now_ms)
    if now_ms < state.window_start_ms:
        raise ValueError(
            f"now_ms {now_ms} is earlier than state.window_start_ms {state.window_start_ms}"
        )
    cost = _require_cost(cost, config.limit)

    start = _window_start(config, now_ms)
    count = state.count if state.window_start_ms == start else 0

    if count + cost <= config.limit:
        count += cost
        next_state = FixedWindowState(window_start_ms=start, count=count)
        return FixedWindowDecision(
            allowed=True,
            state=next_state,
            remaining=config.limit - count,
            retry_after_ms=0,
        )

    next_state = FixedWindowState(window_start_ms=start, count=count)
    return FixedWindowDecision(
        allowed=False,
        state=next_state,
        remaining=config.limit - count,
        retry_after_ms=start + config.window_ms - now_ms,
    )
