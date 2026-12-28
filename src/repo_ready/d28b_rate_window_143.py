"""Deterministic token-bucket and fixed-window rate limiter state evaluators.

Pure standard library.  Time is an injected, non-negative integer timestamp
(for example seconds or milliseconds; the unit only has to be consistent), and
all arithmetic is integer arithmetic, so results never depend on the wall
clock or on floating point rounding.

- :func:`evaluate_token_bucket` refills a bucket by ``refill_tokens`` every
  whole ``refill_interval`` elapsed, capped at ``capacity``, then tries to
  spend ``cost`` tokens.
- :func:`evaluate_fixed_window` counts requests in windows aligned to
  multiples of ``window``; the count resets when a new window starts.

Both return a :class:`RateDecision` carrying the new state, which the caller
passes back in on the next request.  ``state=None`` means "no history": a
full bucket or an empty window.  The ``replay_*`` helpers evaluate a batch of
request timestamps in ascending order, so the result does not depend on the
order the timestamps were given in.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Generic, TypeVar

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


def _require_int(name: str, value: object, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


@dataclass(frozen=True)
class TokenBucketConfig:
    """A bucket of ``capacity`` tokens gaining ``refill_tokens`` per ``refill_interval``."""

    capacity: int
    refill_tokens: int
    refill_interval: int

    def __post_init__(self) -> None:
        _require_int("capacity", self.capacity, minimum=1)
        _require_int("refill_tokens", self.refill_tokens, minimum=1)
        _require_int("refill_interval", self.refill_interval, minimum=1)


@dataclass(frozen=True)
class TokenBucketState:
    """Tokens left and the timestamp up to which refills have been credited."""

    tokens: int
    last_refill: int

    def __post_init__(self) -> None:
        _require_int("tokens", self.tokens, minimum=0)
        _require_int("last_refill", self.last_refill, minimum=0)


@dataclass(frozen=True)
class FixedWindowConfig:
    """At most ``limit`` units of cost per aligned window of length ``window``."""

    limit: int
    window: int

    def __post_init__(self) -> None:
        _require_int("limit", self.limit, minimum=1)
        _require_int("window", self.window, minimum=1)


@dataclass(frozen=True)
class FixedWindowState:
    """Cost consumed so far in the window starting at ``window_start``."""

    window_start: int
    count: int

    def __post_init__(self) -> None:
        _require_int("window_start", self.window_start, minimum=0)
        _require_int("count", self.count, minimum=0)


StateT = TypeVar("StateT", TokenBucketState, FixedWindowState)


@dataclass(frozen=True)
class RateDecision(Generic[StateT]):
    """Outcome of one request.

    ``remaining`` is the capacity left after the request, and ``retry_after``
    is how long until the same request could succeed (``0`` when allowed).
    """

    allowed: bool
    remaining: int
    retry_after: int
    state: StateT


def evaluate_token_bucket(
    config: TokenBucketConfig,
    state: TokenBucketState | None,
    *,
    now: int,
    cost: int = 1,
) -> RateDecision[TokenBucketState]:
    """Refill the bucket up to ``now`` and try to spend ``cost`` tokens."""
    if not isinstance(config, TokenBucketConfig):
        raise ValueError(f"config must be a TokenBucketConfig, got {config!r}")
    _require_int("now", now, minimum=0)
    _require_int("cost", cost, minimum=1)
    if cost > config.capacity:
        raise ValueError(f"cost {cost} exceeds bucket capacity {config.capacity}")
    if state is None:
        state = TokenBucketState(tokens=config.capacity, last_refill=now)
    elif not isinstance(state, TokenBucketState):
        raise ValueError(f"state must be a TokenBucketState or None, got {state!r}")
    elif state.tokens > config.capacity:
        raise ValueError(f"state tokens {state.tokens} exceed capacity {config.capacity}")
    elif now < state.last_refill:
        raise ValueError(f"now {now} is before last refill {state.last_refill}")

    intervals = (now - state.last_refill) // config.refill_interval
    tokens = min(config.capacity, state.tokens + intervals * config.refill_tokens)
    last_refill = state.last_refill + intervals * config.refill_interval

    if tokens >= cost:
        tokens -= cost
        return RateDecision(True, tokens, 0, TokenBucketState(tokens, last_refill))

    missing_intervals = -(-(cost - tokens) // config.refill_tokens)
    retry_after = last_refill + missing_intervals * config.refill_interval - now
    return RateDecision(False, tokens, retry_after, TokenBucketState(tokens, last_refill))


def evaluate_fixed_window(
    config: FixedWindowConfig,
    state: FixedWindowState | None,
    *,
    now: int,
    cost: int = 1,
) -> RateDecision[FixedWindowState]:
    """Count ``cost`` against the window containing ``now`` if it still fits."""
    if not isinstance(config, FixedWindowConfig):
        raise ValueError(f"config must be a FixedWindowConfig, got {config!r}")
    _require_int("now", now, minimum=0)
    _require_int("cost", cost, minimum=1)
    if cost > config.limit:
        raise ValueError(f"cost {cost} exceeds window limit {config.limit}")
    if state is not None and not isinstance(state, FixedWindowState):
        raise ValueError(f"state must be a FixedWindowState or None, got {state!r}")

    window_start = now - now % config.window
    count = 0
    if state is not None:
        if state.window_start % config.window:
            raise ValueError(f"state window_start {state.window_start} is not aligned to {config.window}")
        if state.count > config.limit:
            raise ValueError(f"state count {state.count} exceeds limit {config.limit}")
        if window_start < state.window_start:
            raise ValueError(f"now {now} is before window start {state.window_start}")
        if window_start == state.window_start:
            count = state.count

    if count + cost <= config.limit:
        count += cost
        return RateDecision(True, config.limit - count, 0, FixedWindowState(window_start, count))

    retry_after = window_start + config.window - now
    return RateDecision(False, config.limit - count, retry_after, FixedWindowState(window_start, count))


def _sorted_timestamps(timestamps: Iterable[int]) -> list[int]:
    if isinstance(timestamps, (str, bytes)) or not isinstance(timestamps, Iterable):
        raise ValueError(f"timestamps must be an iterable of integers, got {timestamps!r}")
    values = list(timestamps)
    for value in values:
        _require_int("timestamp", value, minimum=0)
    return sorted(values)


def replay_token_bucket(
    config: TokenBucketConfig,
    timestamps: Iterable[int],
    *,
    state: TokenBucketState | None = None,
) -> list[RateDecision[TokenBucketState]]:
    """Evaluate one unit-cost request per timestamp, in ascending time order."""
    decisions: list[RateDecision[TokenBucketState]] = []
    for now in _sorted_timestamps(timestamps):
        decision = evaluate_token_bucket(config, state, now=now)
        decisions.append(decision)
        state = decision.state
    return decisions


def replay_fixed_window(
    config: FixedWindowConfig,
    timestamps: Iterable[int],
    *,
    state: FixedWindowState | None = None,
) -> list[RateDecision[FixedWindowState]]:
    """Evaluate one unit-cost request per timestamp, in ascending time order."""
    decisions: list[RateDecision[FixedWindowState]] = []
    for now in _sorted_timestamps(timestamps):
        decision = evaluate_fixed_window(config, state, now=now)
        decisions.append(decision)
        state = decision.state
    return decisions
