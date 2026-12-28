"""Deterministic token-bucket and fixed-window rate limiter state evaluators.

Both limiters are pure functions over immutable state: each call takes a
configuration, the previous state (or ``None`` for a fresh limiter), the
current timestamp and a request cost, and returns a :class:`RateDecision`
holding the verdict and the next state.  Nothing reads a clock.

All quantities are non-negative integers (timestamps in whatever unit the
caller chooses, e.g. milliseconds), so results never depend on floating point
rounding.  The token bucket refills ``refill_tokens`` tokens at every full
``refill_interval`` elapsed; fixed windows are aligned to multiples of
``window`` starting at timestamp ``0``.

Invalid input (wrong types, ``bool`` used as an integer, negative values, a
cost that can never be satisfied, timestamps moving backwards) raises
``ValueError``.  Only the standard library is used.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

__all__ = [
    "FixedWindowConfig",
    "FixedWindowState",
    "RateDecision",
    "TokenBucketConfig",
    "TokenBucketState",
    "evaluate_fixed_window",
    "evaluate_token_bucket",
    "replay_fixed_window",
    "replay_token_bucket",
]


def _require_int(name: str, value: object, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


@dataclass(frozen=True)
class TokenBucketConfig:
    """Bucket holding at most ``capacity`` tokens, refilled in fixed steps."""

    capacity: int
    refill_tokens: int
    refill_interval: int

    def __post_init__(self) -> None:
        _require_int("capacity", self.capacity, 1)
        _require_int("refill_tokens", self.refill_tokens, 1)
        _require_int("refill_interval", self.refill_interval, 1)


@dataclass(frozen=True)
class TokenBucketState:
    """Tokens available as of ``last_refill``, the latest refill boundary."""

    tokens: int
    last_refill: int

    def __post_init__(self) -> None:
        _require_int("tokens", self.tokens, 0)
        _require_int("last_refill", self.last_refill, 0)


@dataclass(frozen=True)
class FixedWindowConfig:
    """At most ``limit`` cost units per aligned window of length ``window``."""

    limit: int
    window: int

    def __post_init__(self) -> None:
        _require_int("limit", self.limit, 1)
        _require_int("window", self.window, 1)


@dataclass(frozen=True)
class FixedWindowState:
    """Cost units consumed so far in the window starting at ``window_start``."""

    window_start: int
    count: int

    def __post_init__(self) -> None:
        _require_int("window_start", self.window_start, 0)
        _require_int("count", self.count, 0)


@dataclass(frozen=True)
class RateDecision:
    """Outcome of one request.

    ``remaining`` is the capacity left after the request, ``retry_after`` is
    the delay until the same request could succeed (``0`` when allowed), and
    ``state`` is the state to pass to the next evaluation.
    """

    allowed: bool
    remaining: int
    retry_after: int
    state: TokenBucketState | FixedWindowState


def evaluate_token_bucket(
    config: TokenBucketConfig,
    state: TokenBucketState | None,
    now: int,
    cost: int = 1,
) -> RateDecision:
    """Evaluate a request of ``cost`` tokens at ``now``.

    A ``None`` state is a full bucket whose refill clock starts at ``now``.
    """
    if not isinstance(config, TokenBucketConfig):
        raise ValueError("config must be a TokenBucketConfig")
    _require_int("now", now, 0)
    _require_int("cost", cost, 1)
    if cost > config.capacity:
        raise ValueError(f"cost {cost} exceeds bucket capacity {config.capacity}")
    if state is None:
        state = TokenBucketState(tokens=config.capacity, last_refill=now)
    elif not isinstance(state, TokenBucketState):
        raise ValueError("state must be a TokenBucketState or None")
    if state.tokens > config.capacity:
        raise ValueError(f"state tokens {state.tokens} exceed capacity {config.capacity}")
    if now < state.last_refill:
        raise ValueError(f"now {now} is earlier than last refill {state.last_refill}")

    intervals = (now - state.last_refill) // config.refill_interval
    tokens = min(config.capacity, state.tokens + intervals * config.refill_tokens)
    last_refill = state.last_refill + intervals * config.refill_interval

    if tokens >= cost:
        tokens -= cost
        return RateDecision(True, tokens, 0, TokenBucketState(tokens, last_refill))

    intervals_needed = -(-(cost - tokens) // config.refill_tokens)
    retry_after = last_refill + intervals_needed * config.refill_interval - now
    return RateDecision(False, tokens, retry_after, TokenBucketState(tokens, last_refill))


def evaluate_fixed_window(
    config: FixedWindowConfig,
    state: FixedWindowState | None,
    now: int,
    cost: int = 1,
) -> RateDecision:
    """Evaluate a request of ``cost`` units at ``now``.

    A ``None`` state, or a state from an earlier window, starts the window
    containing ``now`` with a zero count.
    """
    if not isinstance(config, FixedWindowConfig):
        raise ValueError("config must be a FixedWindowConfig")
    _require_int("now", now, 0)
    _require_int("cost", cost, 1)
    if cost > config.limit:
        raise ValueError(f"cost {cost} exceeds window limit {config.limit}")
    if state is not None and not isinstance(state, FixedWindowState):
        raise ValueError("state must be a FixedWindowState or None")

    window_start = now - now % config.window
    count = 0
    if state is not None:
        if state.window_start % config.window:
            raise ValueError(f"state window_start {state.window_start} is not window-aligned")
        if state.window_start > window_start:
            raise ValueError(f"now {now} is earlier than window start {state.window_start}")
        if state.count > config.limit:
            raise ValueError(f"state count {state.count} exceeds limit {config.limit}")
        if state.window_start == window_start:
            count = state.count

    if count + cost <= config.limit:
        count += cost
        return RateDecision(
            True, config.limit - count, 0, FixedWindowState(window_start, count)
        )
    retry_after = window_start + config.window - now
    return RateDecision(
        False, config.limit - count, retry_after, FixedWindowState(window_start, count)
    )


def _require_timestamps(timestamps: object) -> Sequence[int]:
    if isinstance(timestamps, (str, bytes)) or not isinstance(timestamps, Sequence):
        raise ValueError("timestamps must be a sequence of integers")
    previous = 0
    for index, value in enumerate(timestamps):
        _require_int(f"timestamps[{index}]", value, 0)
        if value < previous:
            raise ValueError(f"timestamps must be non-decreasing (index {index})")
        previous = value
    return timestamps


def replay_token_bucket(
    config: TokenBucketConfig, timestamps: Sequence[int], cost: int = 1
) -> tuple[RateDecision, ...]:
    """Evaluate one request per timestamp, in order, from a full bucket."""
    if not isinstance(config, TokenBucketConfig):
        raise ValueError("config must be a TokenBucketConfig")
    _require_int("cost", cost, 1)
    state: TokenBucketState | None = None
    decisions = []
    for now in _require_timestamps(timestamps):
        decision = evaluate_token_bucket(config, state, now, cost)
        state = decision.state  # type: ignore[assignment]
        decisions.append(decision)
    return tuple(decisions)


def replay_fixed_window(
    config: FixedWindowConfig, timestamps: Sequence[int], cost: int = 1
) -> tuple[RateDecision, ...]:
    """Evaluate one request per timestamp, in order, from an empty window."""
    if not isinstance(config, FixedWindowConfig):
        raise ValueError("config must be a FixedWindowConfig")
    _require_int("cost", cost, 1)
    state: FixedWindowState | None = None
    decisions = []
    for now in _require_timestamps(timestamps):
        decision = evaluate_fixed_window(config, state, now, cost)
        state = decision.state  # type: ignore[assignment]
        decisions.append(decision)
    return tuple(decisions)
