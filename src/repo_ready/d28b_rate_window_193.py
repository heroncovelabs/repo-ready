"""Deterministic token-bucket and fixed-window rate limiter evaluators (d28b-193).

Both limiters work on integer timestamps (any non-negative tick unit, such as
milliseconds) and integer token counts, so evaluation never depends on
floating-point rounding or the wall clock.

``token_bucket_step`` and ``fixed_window_step`` advance an immutable state by
one request and return the new state together with a :class:`Decision`.
``evaluate_token_bucket`` and ``evaluate_fixed_window`` fold a whole batch of
request timestamps, processing them in ascending order so the same input
always yields the same decisions regardless of the order it was given in.

Invalid configuration, state or request values raise ``ValueError``.  Only the
standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple

__all__ = [
    "Decision",
    "FixedWindowConfig",
    "FixedWindowState",
    "TokenBucketConfig",
    "TokenBucketState",
    "evaluate_fixed_window",
    "evaluate_token_bucket",
    "fixed_window_step",
    "refill_token_bucket",
    "token_bucket_step",
]


@dataclass(frozen=True)
class Decision:
    """Outcome of a single request.

    ``remaining`` is the capacity left after the request; ``retry_after`` is
    the number of ticks until the request could succeed (``0`` if allowed).
    """

    timestamp: int
    allowed: bool
    remaining: int
    retry_after: int


@dataclass(frozen=True)
class TokenBucketConfig:
    """A bucket of ``capacity`` tokens gaining ``refill_tokens`` every ``refill_interval`` ticks."""

    capacity: int
    refill_tokens: int
    refill_interval: int

    def __post_init__(self) -> None:
        _require_int(self.capacity, "capacity", minimum=1)
        _require_int(self.refill_tokens, "refill_tokens", minimum=1)
        _require_int(self.refill_interval, "refill_interval", minimum=1)


@dataclass(frozen=True)
class TokenBucketState:
    """Tokens currently available and the timestamp of the last refill boundary."""

    tokens: int
    last_refill: int

    def __post_init__(self) -> None:
        _require_int(self.tokens, "tokens", minimum=0)
        _require_int(self.last_refill, "last_refill", minimum=0)


@dataclass(frozen=True)
class FixedWindowConfig:
    """At most ``limit`` units per window of ``window_size`` ticks, aligned to tick 0."""

    limit: int
    window_size: int

    def __post_init__(self) -> None:
        _require_int(self.limit, "limit", minimum=1)
        _require_int(self.window_size, "window_size", minimum=1)


@dataclass(frozen=True)
class FixedWindowState:
    """Start of the current window and the units already consumed in it."""

    window_start: int
    count: int

    def __post_init__(self) -> None:
        _require_int(self.window_start, "window_start", minimum=0)
        _require_int(self.count, "count", minimum=0)


def refill_token_bucket(config: TokenBucketConfig, state: TokenBucketState, now: int) -> TokenBucketState:
    """Return ``state`` with all whole refill intervals up to ``now`` applied."""
    _validate_token_bucket(config, state)
    _require_int(now, "now", minimum=0)
    if now < state.last_refill:
        raise ValueError("now must not be earlier than last_refill")
    intervals = (now - state.last_refill) // config.refill_interval
    tokens = min(config.capacity, state.tokens + intervals * config.refill_tokens)
    return TokenBucketState(tokens=tokens, last_refill=state.last_refill + intervals * config.refill_interval)


def token_bucket_step(
    config: TokenBucketConfig,
    state: Optional[TokenBucketState],
    now: int,
    cost: int = 1,
) -> Tuple[TokenBucketState, Decision]:
    """Evaluate one request of ``cost`` tokens at ``now``.

    A ``state`` of ``None`` means a full bucket whose refill clock starts at
    ``now``.  Denied requests consume nothing.
    """
    _require_type(config, TokenBucketConfig, "config")
    _require_cost(cost, config.capacity, "capacity")
    if state is None:
        _require_int(now, "now", minimum=0)
        state = TokenBucketState(tokens=config.capacity, last_refill=now)
    state = refill_token_bucket(config, state, now)
    if state.tokens >= cost:
        tokens = state.tokens - cost
        return TokenBucketState(tokens, state.last_refill), Decision(now, True, tokens, 0)
    intervals_needed = -(-(cost - state.tokens) // config.refill_tokens)
    retry_at = state.last_refill + intervals_needed * config.refill_interval
    return state, Decision(now, False, state.tokens, retry_at - now)


def fixed_window_step(
    config: FixedWindowConfig,
    state: Optional[FixedWindowState],
    now: int,
    cost: int = 1,
) -> Tuple[FixedWindowState, Decision]:
    """Evaluate one request of ``cost`` units at ``now``.

    A ``state`` of ``None`` means no usage yet.  Denied requests consume nothing.
    """
    _require_type(config, FixedWindowConfig, "config")
    _require_int(now, "now", minimum=0)
    _require_cost(cost, config.limit, "limit")
    window_start = now - now % config.window_size
    if state is not None:
        _validate_fixed_window(config, state)
        if window_start < state.window_start:
            raise ValueError("now must not be earlier than window_start")
    if state is None or state.window_start != window_start:
        state = FixedWindowState(window_start=window_start, count=0)
    if state.count + cost <= config.limit:
        count = state.count + cost
        return FixedWindowState(window_start, count), Decision(now, True, config.limit - count, 0)
    retry_after = window_start + config.window_size - now
    return state, Decision(now, False, config.limit - state.count, retry_after)


def evaluate_token_bucket(config: TokenBucketConfig, timestamps: Iterable[int], cost: int = 1) -> List[Decision]:
    """Evaluate requests at ``timestamps`` (sorted ascending) against a full bucket."""
    state: Optional[TokenBucketState] = None
    decisions = []
    for now in _sorted_timestamps(timestamps):
        state, decision = token_bucket_step(config, state, now, cost)
        decisions.append(decision)
    return decisions


def evaluate_fixed_window(config: FixedWindowConfig, timestamps: Iterable[int], cost: int = 1) -> List[Decision]:
    """Evaluate requests at ``timestamps`` (sorted ascending) starting with no usage."""
    state: Optional[FixedWindowState] = None
    decisions = []
    for now in _sorted_timestamps(timestamps):
        state, decision = fixed_window_step(config, state, now, cost)
        decisions.append(decision)
    return decisions


def _validate_token_bucket(config: TokenBucketConfig, state: TokenBucketState) -> None:
    _require_type(config, TokenBucketConfig, "config")
    _require_type(state, TokenBucketState, "state")
    if state.tokens > config.capacity:
        raise ValueError("tokens must not exceed capacity")


def _validate_fixed_window(config: FixedWindowConfig, state: FixedWindowState) -> None:
    _require_type(state, FixedWindowState, "state")
    if state.window_start % config.window_size:
        raise ValueError("window_start must be aligned to window_size")
    if state.count > config.limit:
        raise ValueError("count must not exceed limit")


def _sorted_timestamps(timestamps: Iterable[int]) -> List[int]:
    if isinstance(timestamps, (str, bytes)):
        raise ValueError("timestamps must be an iterable of integers")
    try:
        values = list(timestamps)
    except TypeError:
        raise ValueError("timestamps must be an iterable of integers") from None
    for value in values:
        _require_int(value, "timestamp", minimum=0)
    return sorted(values)


def _require_cost(cost: int, maximum: int, maximum_name: str) -> None:
    _require_int(cost, "cost", minimum=1)
    if cost > maximum:
        raise ValueError(f"cost must not exceed {maximum_name}")


def _require_type(value: object, expected: type, name: str) -> None:
    if not isinstance(value, expected):
        raise ValueError(f"{name} must be a {expected.__name__}")


def _require_int(value: int, name: str, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
