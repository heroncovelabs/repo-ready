"""Deterministic token-bucket and fixed-window rate limiter state evaluators.

Pure standard library.  Nothing here reads a clock: every evaluation takes an
injected integer timestamp ``now`` (any unit, e.g. seconds or milliseconds,
as long as configs use the same unit), so results are fully reproducible.

- :func:`evaluate_token_bucket` refills a bucket of ``capacity`` tokens by
  ``refill_amount`` tokens per whole elapsed ``refill_interval`` and admits a
  request when enough tokens are available.
- :func:`evaluate_fixed_window` counts requests in windows of ``window``
  ticks aligned to timestamp ``0`` and admits a request while the window
  count stays within ``limit``.

Both return a decision holding the new state; a denied request leaves the
tokens or count untouched.  :func:`replay_token_bucket` and
:func:`replay_fixed_window` evaluate a batch of ``(timestamp, cost)`` events
in timestamp order (ties keep input order), so the outcome never depends on
how the caller happened to order simultaneous-looking input.

All quantities are non-negative integers; ``bool`` and other types are
rejected with :class:`TypeError`, out-of-range values with :class:`ValueError`.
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


def _check_int(name: str, value: object, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


@dataclass(frozen=True)
class TokenBucketConfig:
    """Bucket holding up to ``capacity`` tokens, refilled in whole intervals."""

    capacity: int
    refill_amount: int
    refill_interval: int

    def __post_init__(self) -> None:
        _check_int("capacity", self.capacity, 1)
        _check_int("refill_amount", self.refill_amount, 1)
        _check_int("refill_interval", self.refill_interval, 1)


@dataclass(frozen=True)
class TokenBucketState:
    """Tokens available as of ``last_refill``, the last refill boundary."""

    tokens: int
    last_refill: int

    def __post_init__(self) -> None:
        _check_int("tokens", self.tokens, 0)
        _check_int("last_refill", self.last_refill, 0)


@dataclass(frozen=True)
class TokenBucketDecision:
    """Outcome of one token-bucket evaluation.

    ``retry_after`` is ``0`` when allowed, otherwise the ticks until enough
    tokens will have been refilled for the same cost.
    """

    allowed: bool
    remaining: int
    retry_after: int
    state: TokenBucketState


@dataclass(frozen=True)
class FixedWindowConfig:
    """Admit at most ``limit`` cost units per window of ``window`` ticks."""

    limit: int
    window: int

    def __post_init__(self) -> None:
        _check_int("limit", self.limit, 1)
        _check_int("window", self.window, 1)


@dataclass(frozen=True)
class FixedWindowState:
    """Cost units ``count`` consumed in the window starting at ``window_start``."""

    window_start: int
    count: int

    def __post_init__(self) -> None:
        _check_int("window_start", self.window_start, 0)
        _check_int("count", self.count, 0)


@dataclass(frozen=True)
class FixedWindowDecision:
    """Outcome of one fixed-window evaluation.

    ``retry_after`` is ``0`` when allowed, otherwise the ticks until the
    current window ends.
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
    """Evaluate one request of ``cost`` tokens at ``now``.

    A ``state`` of ``None`` starts with a full bucket at ``now``.
    """
    if not isinstance(config, TokenBucketConfig):
        raise TypeError("config must be a TokenBucketConfig")
    _check_int("now", now, 0)
    _check_int("cost", cost, 1)
    if cost > config.capacity:
        raise ValueError(f"cost {cost} exceeds capacity {config.capacity}")
    if state is None:
        state = TokenBucketState(tokens=config.capacity, last_refill=now)
    elif not isinstance(state, TokenBucketState):
        raise TypeError("state must be a TokenBucketState or None")
    if state.tokens > config.capacity:
        raise ValueError(f"tokens {state.tokens} exceed capacity {config.capacity}")
    if now < state.last_refill:
        raise ValueError(f"now {now} is before last_refill {state.last_refill}")

    intervals = (now - state.last_refill) // config.refill_interval
    tokens = min(config.capacity, state.tokens + intervals * config.refill_amount)
    last_refill = state.last_refill + intervals * config.refill_interval
    if tokens == config.capacity:
        # A full bucket gains nothing from a partial interval; restart it now.
        last_refill = now

    if tokens >= cost:
        tokens -= cost
        return TokenBucketDecision(
            allowed=True,
            remaining=tokens,
            retry_after=0,
            state=TokenBucketState(tokens=tokens, last_refill=last_refill),
        )
    needed = -(-(cost - tokens) // config.refill_amount)
    retry_after = last_refill + needed * config.refill_interval - now
    return TokenBucketDecision(
        allowed=False,
        remaining=tokens,
        retry_after=retry_after,
        state=TokenBucketState(tokens=tokens, last_refill=last_refill),
    )


def evaluate_fixed_window(
    config: FixedWindowConfig,
    state: FixedWindowState | None,
    now: int,
    cost: int = 1,
) -> FixedWindowDecision:
    """Evaluate one request of ``cost`` units at ``now``.

    A ``state`` of ``None`` or one from an earlier window starts a fresh
    window containing ``now``.
    """
    if not isinstance(config, FixedWindowConfig):
        raise TypeError("config must be a FixedWindowConfig")
    _check_int("now", now, 0)
    _check_int("cost", cost, 1)
    if cost > config.limit:
        raise ValueError(f"cost {cost} exceeds limit {config.limit}")
    if state is not None and not isinstance(state, FixedWindowState):
        raise TypeError("state must be a FixedWindowState or None")

    window_start = now - now % config.window
    count = 0
    if state is not None:
        if state.window_start % config.window:
            raise ValueError(
                f"window_start {state.window_start} is not aligned to window {config.window}"
            )
        if state.count > config.limit:
            raise ValueError(f"count {state.count} exceeds limit {config.limit}")
        if state.window_start > window_start:
            raise ValueError(f"now {now} is before window_start {state.window_start}")
        if state.window_start == window_start:
            count = state.count

    if count + cost <= config.limit:
        count += cost
        return FixedWindowDecision(
            allowed=True,
            remaining=config.limit - count,
            retry_after=0,
            state=FixedWindowState(window_start=window_start, count=count),
        )
    return FixedWindowDecision(
        allowed=False,
        remaining=config.limit - count,
        retry_after=window_start + config.window - now,
        state=FixedWindowState(window_start=window_start, count=count),
    )


def _ordered_events(events: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    checked = []
    for index, event in enumerate(events):
        if not isinstance(event, tuple) or len(event) != 2:
            raise TypeError(f"event {index} must be a (timestamp, cost) tuple")
        timestamp, cost = event
        _check_int(f"event {index} timestamp", timestamp, 0)
        _check_int(f"event {index} cost", cost, 1)
        checked.append((timestamp, cost))
    return sorted(checked, key=lambda event: event[0])


def replay_token_bucket(
    config: TokenBucketConfig,
    events: Iterable[tuple[int, int]],
    state: TokenBucketState | None = None,
) -> list[TokenBucketDecision]:
    """Evaluate ``(timestamp, cost)`` events in timestamp order, chaining state."""
    decisions = []
    for timestamp, cost in _ordered_events(events):
        decision = evaluate_token_bucket(config, state, timestamp, cost)
        decisions.append(decision)
        state = decision.state
    return decisions


def replay_fixed_window(
    config: FixedWindowConfig,
    events: Iterable[tuple[int, int]],
    state: FixedWindowState | None = None,
) -> list[FixedWindowDecision]:
    """Evaluate ``(timestamp, cost)`` events in timestamp order, chaining state."""
    decisions = []
    for timestamp, cost in _ordered_events(events):
        decision = evaluate_fixed_window(config, state, timestamp, cost)
        decisions.append(decision)
        state = decision.state
    return decisions
