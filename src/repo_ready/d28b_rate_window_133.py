"""Deterministic rate-limiter state evaluators (variant d28b-133).

Two pure evaluators are provided. Neither reads a clock: the caller passes
``now_ms`` explicitly, so results depend only on the inputs.

- :func:`evaluate_token_bucket` applies a discrete token bucket. Every
  ``refill_interval_ms`` the bucket gains ``refill_amount`` tokens, up to
  ``capacity``. A request for ``cost`` tokens is allowed when enough tokens are
  available; otherwise nothing is consumed and ``retry_after_ms`` says when the
  request would succeed.
- :func:`evaluate_fixed_window` counts requests in epoch-aligned windows of
  ``window_ms`` milliseconds (window starts are multiples of ``window_ms``).

All times are integer milliseconds. Timestamps must be non-decreasing across
calls; a time earlier than the state's clock raises ``ValueError``. Wrongly
typed arguments raise ``TypeError``; out-of-range values raise ``ValueError``.
:func:`replay_token_bucket` and :func:`replay_fixed_window` apply an ordered
sequence of timestamps in one call.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

__all__ = [
    "TokenBucketConfig",
    "TokenBucketState",
    "TokenBucketDecision",
    "FixedWindowConfig",
    "FixedWindowState",
    "FixedWindowDecision",
    "initial_token_bucket_state",
    "initial_fixed_window_state",
    "evaluate_token_bucket",
    "evaluate_fixed_window",
    "replay_token_bucket",
    "replay_fixed_window",
]


def _check_int(name: str, value: object, minimum: int) -> int:
    # ``type(...) is int`` rejects bool and int subclasses, floats and strings.
    if type(value) is not int:
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _check_instance(name: str, value: object, cls: type) -> None:
    if not isinstance(value, cls):
        raise TypeError(f"{name} must be a {cls.__name__}, got {type(value).__name__}")


@dataclass(frozen=True)
class TokenBucketConfig:
    """Bucket parameters: ``capacity`` tokens, refilled ``refill_amount`` per interval."""

    capacity: int
    refill_amount: int
    refill_interval_ms: int

    def __post_init__(self) -> None:
        _check_int("capacity", self.capacity, 1)
        _check_int("refill_amount", self.refill_amount, 1)
        _check_int("refill_interval_ms", self.refill_interval_ms, 1)


@dataclass(frozen=True)
class TokenBucketState:
    """Tokens currently available and the time up to which refills were applied."""

    tokens: int
    last_refill_ms: int

    def __post_init__(self) -> None:
        _check_int("tokens", self.tokens, 0)
        _check_int("last_refill_ms", self.last_refill_ms, 0)


@dataclass(frozen=True)
class TokenBucketDecision:
    """Result of one token-bucket check.

    ``state`` is the bucket after the check. ``retry_after_ms`` is 0 when
    allowed, otherwise the milliseconds until ``cost`` tokens are available.
    """

    allowed: bool
    state: TokenBucketState
    retry_after_ms: int


@dataclass(frozen=True)
class FixedWindowConfig:
    """At most ``limit`` units per epoch-aligned window of ``window_ms`` ms."""

    limit: int
    window_ms: int

    def __post_init__(self) -> None:
        _check_int("limit", self.limit, 1)
        _check_int("window_ms", self.window_ms, 1)


@dataclass(frozen=True)
class FixedWindowState:
    """Start of the current window and the units counted in it."""

    window_start_ms: int
    count: int

    def __post_init__(self) -> None:
        _check_int("window_start_ms", self.window_start_ms, 0)
        _check_int("count", self.count, 0)


@dataclass(frozen=True)
class FixedWindowDecision:
    """Result of one fixed-window check.

    ``remaining`` is the units still available in the window after the check.
    ``retry_after_ms`` is 0 when allowed, otherwise the milliseconds until the
    next window starts.
    """

    allowed: bool
    state: FixedWindowState
    remaining: int
    retry_after_ms: int


def initial_token_bucket_state(config: TokenBucketConfig, now_ms: int) -> TokenBucketState:
    """A full bucket whose refill clock starts at ``now_ms``."""
    _check_instance("config", config, TokenBucketConfig)
    _check_int("now_ms", now_ms, 0)
    return TokenBucketState(tokens=config.capacity, last_refill_ms=now_ms)


def initial_fixed_window_state(config: FixedWindowConfig, now_ms: int) -> FixedWindowState:
    """An empty window containing ``now_ms``."""
    _check_instance("config", config, FixedWindowConfig)
    _check_int("now_ms", now_ms, 0)
    return FixedWindowState(window_start_ms=now_ms - now_ms % config.window_ms, count=0)


def evaluate_token_bucket(
    state: TokenBucketState,
    config: TokenBucketConfig,
    now_ms: int,
    cost: int = 1,
) -> TokenBucketDecision:
    """Refill the bucket up to ``now_ms`` and try to take ``cost`` tokens.

    Refills are whole intervals: the refill clock advances by the intervals
    that have elapsed. When the bucket reaches ``capacity`` the clock is reset
    to ``now_ms``, because the spare time cannot be banked.
    """
    _check_instance("state", state, TokenBucketState)
    _check_instance("config", config, TokenBucketConfig)
    _check_int("now_ms", now_ms, 0)
    _check_int("cost", cost, 1)
    if now_ms < state.last_refill_ms:
        raise ValueError(
            f"now_ms {now_ms} is earlier than last_refill_ms {state.last_refill_ms}"
        )
    if state.tokens > config.capacity:
        raise ValueError(f"tokens {state.tokens} exceeds capacity {config.capacity}")
    if cost > config.capacity:
        raise ValueError(f"cost {cost} exceeds capacity {config.capacity}")

    steps = (now_ms - state.last_refill_ms) // config.refill_interval_ms
    refilled = state.tokens + steps * config.refill_amount
    if refilled >= config.capacity:
        tokens, last = config.capacity, now_ms
    else:
        tokens = refilled
        last = state.last_refill_ms + steps * config.refill_interval_ms

    if tokens >= cost:
        new_state = TokenBucketState(tokens=tokens - cost, last_refill_ms=last)
        return TokenBucketDecision(allowed=True, state=new_state, retry_after_ms=0)

    needed_steps = -(-(cost - tokens) // config.refill_amount)  # ceiling division
    ready_at = last + needed_steps * config.refill_interval_ms
    new_state = TokenBucketState(tokens=tokens, last_refill_ms=last)
    return TokenBucketDecision(allowed=False, state=new_state, retry_after_ms=ready_at - now_ms)


def evaluate_fixed_window(
    state: FixedWindowState,
    config: FixedWindowConfig,
    now_ms: int,
    cost: int = 1,
) -> FixedWindowDecision:
    """Count ``cost`` units in the window containing ``now_ms`` if they fit."""
    _check_instance("state", state, FixedWindowState)
    _check_instance("config", config, FixedWindowConfig)
    _check_int("now_ms", now_ms, 0)
    _check_int("cost", cost, 1)
    if state.window_start_ms % config.window_ms != 0:
        raise ValueError(
            f"window_start_ms {state.window_start_ms} is not aligned to window_ms {config.window_ms}"
        )
    if state.count > config.limit:
        raise ValueError(f"count {state.count} exceeds limit {config.limit}")
    if now_ms < state.window_start_ms:
        raise ValueError(
            f"now_ms {now_ms} is earlier than window_start_ms {state.window_start_ms}"
        )
    if cost > config.limit:
        raise ValueError(f"cost {cost} exceeds limit {config.limit}")

    window_start = now_ms - now_ms % config.window_ms
    count = state.count if window_start == state.window_start_ms else 0
    window_end = window_start + config.window_ms

    if count + cost <= config.limit:
        new_state = FixedWindowState(window_start_ms=window_start, count=count + cost)
        return FixedWindowDecision(
            allowed=True,
            state=new_state,
            remaining=config.limit - count - cost,
            retry_after_ms=0,
        )
    new_state = FixedWindowState(window_start_ms=window_start, count=count)
    return FixedWindowDecision(
        allowed=False,
        state=new_state,
        remaining=config.limit - count,
        retry_after_ms=window_end - now_ms,
    )


def _check_timestamps(timestamps: object) -> tuple[int, ...]:
    if not isinstance(timestamps, (list, tuple)):
        raise TypeError(f"timestamps must be a list or tuple, got {type(timestamps).__name__}")
    checked: list[int] = []
    previous: int | None = None
    for index, value in enumerate(timestamps):
        _check_int(f"timestamps[{index}]", value, 0)
        if previous is not None and value < previous:
            raise ValueError(
                f"timestamps must be non-decreasing: {value} at index {index} follows {previous}"
            )
        previous = value
        checked.append(value)
    return tuple(checked)


def replay_token_bucket(
    config: TokenBucketConfig,
    timestamps: Sequence[int],
    cost: int = 1,
    state: TokenBucketState | None = None,
) -> tuple[TokenBucketDecision, ...]:
    """Evaluate ``timestamps`` in order. ``state=None`` starts a full bucket at the first timestamp.

    An empty ``timestamps`` returns an empty tuple. A ``state`` supplied with
    an empty sequence is validated and then unused.
    """
    _check_instance("config", config, TokenBucketConfig)
    times = _check_timestamps(timestamps)
    _check_int("cost", cost, 1)
    if state is not None:
        _check_instance("state", state, TokenBucketState)
    if not times:
        return ()
    current = state if state is not None else initial_token_bucket_state(config, times[0])
    decisions: list[TokenBucketDecision] = []
    for now in times:
        decision = evaluate_token_bucket(current, config, now, cost)
        decisions.append(decision)
        current = decision.state
    return tuple(decisions)


def replay_fixed_window(
    config: FixedWindowConfig,
    timestamps: Sequence[int],
    cost: int = 1,
    state: FixedWindowState | None = None,
) -> tuple[FixedWindowDecision, ...]:
    """Evaluate ``timestamps`` in order. ``state=None`` starts an empty window at the first timestamp.

    An empty ``timestamps`` returns an empty tuple. A ``state`` supplied with
    an empty sequence is validated and then unused.
    """
    _check_instance("config", config, FixedWindowConfig)
    times = _check_timestamps(timestamps)
    _check_int("cost", cost, 1)
    if state is not None:
        _check_instance("state", state, FixedWindowState)
    if not times:
        return ()
    current = state if state is not None else initial_fixed_window_state(config, times[0])
    decisions: list[FixedWindowDecision] = []
    for now in times:
        decision = evaluate_fixed_window(current, config, now, cost)
        decisions.append(decision)
        current = decision.state
    return tuple(decisions)
