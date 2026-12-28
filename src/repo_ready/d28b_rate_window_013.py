"""Deterministic token-bucket and fixed-window rate limiter state evaluators.

Both limiters are pure functions over immutable state: each evaluation takes a
configuration, the previous state (or ``None`` for a fresh limiter), the current
time and a request cost, and returns a decision carrying the next state.  Time
is an integer tick count chosen by the caller (seconds, milliseconds, ...), and
all arithmetic is integer-only, so identical inputs always yield identical
decisions.

* :func:`evaluate_token_bucket` refills ``refill_tokens`` whole tokens every
  ``refill_interval`` ticks, up to ``capacity``.  A fresh bucket starts full.
* :func:`evaluate_fixed_window` counts cost inside windows aligned to multiples
  of ``window`` ticks and resets the count when a new window begins.

:func:`replay_token_bucket` and :func:`replay_fixed_window` evaluate a sequence
of request timestamps in order.  Timestamps must be non-decreasing; time moving
backwards is rejected rather than silently reordered.  Every malformed input
raises :class:`TypeError` or :class:`ValueError`.  Only the standard library is
used.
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


def _require_int(name: str, value: object, minimum: int) -> int:
    """Return ``value`` if it is an int (not a bool) of at least ``minimum``."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _check_type(name: str, value: object, expected: type) -> None:
    if not isinstance(value, expected):
        raise TypeError(f"{name} must be a {expected.__name__}, got {type(value).__name__}")


@dataclass(frozen=True)
class TokenBucketConfig:
    """Bucket holding at most ``capacity`` tokens, refilled in whole steps."""

    capacity: int
    refill_tokens: int
    refill_interval: int

    def __post_init__(self) -> None:
        _require_int("capacity", self.capacity, 1)
        _require_int("refill_tokens", self.refill_tokens, 1)
        _require_int("refill_interval", self.refill_interval, 1)


@dataclass(frozen=True)
class TokenBucketState:
    """Tokens available as of tick ``last_refill``."""

    tokens: int
    last_refill: int

    def __post_init__(self) -> None:
        _require_int("tokens", self.tokens, 0)
        _require_int("last_refill", self.last_refill, 0)


@dataclass(frozen=True)
class TokenBucketDecision:
    """Outcome of one token-bucket evaluation.

    ``retry_after`` is ``0`` when allowed, otherwise the number of ticks until
    enough tokens will have been refilled for the same cost.
    """

    allowed: bool
    remaining: int
    retry_after: int
    state: TokenBucketState


@dataclass(frozen=True)
class FixedWindowConfig:
    """At most ``limit`` cost units per aligned window of ``window`` ticks."""

    limit: int
    window: int

    def __post_init__(self) -> None:
        _require_int("limit", self.limit, 1)
        _require_int("window", self.window, 1)


@dataclass(frozen=True)
class FixedWindowState:
    """Cost ``count`` already admitted in the window starting at ``window_start``."""

    window_start: int
    count: int

    def __post_init__(self) -> None:
        _require_int("window_start", self.window_start, 0)
        _require_int("count", self.count, 0)


@dataclass(frozen=True)
class FixedWindowDecision:
    """Outcome of one fixed-window evaluation.

    ``retry_after`` is ``0`` when allowed, otherwise the number of ticks until
    the current window ends.
    """

    allowed: bool
    remaining: int
    retry_after: int
    state: FixedWindowState


def evaluate_token_bucket(
    config: TokenBucketConfig,
    state: TokenBucketState | None,
    now: int,
    cost: int = 1,
) -> TokenBucketDecision:
    """Refill the bucket up to ``now`` and try to take ``cost`` tokens.

    ``state=None`` means a full bucket at ``now``.  A denied request leaves the
    refilled token count untouched.
    """
    _check_type("config", config, TokenBucketConfig)
    _require_int("now", now, 0)
    _require_int("cost", cost, 1)
    if cost > config.capacity:
        raise ValueError(f"cost {cost} exceeds bucket capacity {config.capacity}")
    if state is None:
        state = TokenBucketState(tokens=config.capacity, last_refill=now)
    _check_type("state", state, TokenBucketState)
    if state.tokens > config.capacity:
        raise ValueError(f"state tokens {state.tokens} exceed capacity {config.capacity}")
    if now < state.last_refill:
        raise ValueError(f"now {now} is before last refill {state.last_refill}")

    steps = (now - state.last_refill) // config.refill_interval
    tokens = state.tokens + steps * config.refill_tokens
    if tokens >= config.capacity:
        # A full bucket does not bank partial refill progress.
        tokens = config.capacity
        last_refill = now
    else:
        last_refill = state.last_refill + steps * config.refill_interval

    if tokens >= cost:
        tokens -= cost
        return TokenBucketDecision(True, tokens, 0, TokenBucketState(tokens, last_refill))

    missing_steps = -(-(cost - tokens) // config.refill_tokens)
    retry_after = last_refill + missing_steps * config.refill_interval - now
    return TokenBucketDecision(False, tokens, retry_after, TokenBucketState(tokens, last_refill))


def evaluate_fixed_window(
    config: FixedWindowConfig,
    state: FixedWindowState | None,
    now: int,
    cost: int = 1,
) -> FixedWindowDecision:
    """Try to admit ``cost`` units in the window containing ``now``.

    ``state=None`` means no cost admitted yet.  A denied request does not change
    the window count.
    """
    _check_type("config", config, FixedWindowConfig)
    _require_int("now", now, 0)
    _require_int("cost", cost, 1)
    if cost > config.limit:
        raise ValueError(f"cost {cost} exceeds window limit {config.limit}")
    window_start = now - now % config.window
    if state is None:
        count = 0
    else:
        _check_type("state", state, FixedWindowState)
        if state.window_start % config.window:
            raise ValueError(
                f"state window_start {state.window_start} is not aligned to window {config.window}"
            )
        if state.count > config.limit:
            raise ValueError(f"state count {state.count} exceeds limit {config.limit}")
        if window_start < state.window_start:
            raise ValueError(f"now {now} is before window start {state.window_start}")
        count = state.count if window_start == state.window_start else 0

    if count + cost <= config.limit:
        count += cost
        return FixedWindowDecision(
            True, config.limit - count, 0, FixedWindowState(window_start, count)
        )
    retry_after = window_start + config.window - now
    return FixedWindowDecision(
        False, config.limit - count, retry_after, FixedWindowState(window_start, count)
    )


def _ordered_timestamps(timestamps: Iterable[int]) -> list[int]:
    if isinstance(timestamps, (str, bytes)):
        raise TypeError("timestamps must be an iterable of ints, not a string")
    ordered = list(timestamps)
    for index, value in enumerate(ordered):
        _require_int(f"timestamps[{index}]", value, 0)
        if index and value < ordered[index - 1]:
            raise ValueError(
                f"timestamps must be non-decreasing: {value} follows {ordered[index - 1]}"
            )
    return ordered


def replay_token_bucket(
    config: TokenBucketConfig, timestamps: Iterable[int]
) -> tuple[TokenBucketDecision, ...]:
    """Evaluate unit-cost requests at ``timestamps`` against a fresh bucket."""
    _check_type("config", config, TokenBucketConfig)
    decisions: list[TokenBucketDecision] = []
    state: TokenBucketState | None = None
    for now in _ordered_timestamps(timestamps):
        decision = evaluate_token_bucket(config, state, now)
        decisions.append(decision)
        state = decision.state
    return tuple(decisions)


def replay_fixed_window(
    config: FixedWindowConfig, timestamps: Iterable[int]
) -> tuple[FixedWindowDecision, ...]:
    """Evaluate unit-cost requests at ``timestamps`` against a fresh window."""
    _check_type("config", config, FixedWindowConfig)
    decisions: list[FixedWindowDecision] = []
    state: FixedWindowState | None = None
    for now in _ordered_timestamps(timestamps):
        decision = evaluate_fixed_window(config, state, now)
        decisions.append(decision)
        state = decision.state
    return tuple(decisions)
