"""Deterministic token-bucket and fixed-window rate limiter evaluators.

Pure standard library and integer arithmetic only, so results never depend on
floating point rounding or the wall clock.  Timestamps are non-negative
integers in any caller-chosen unit (seconds, milliseconds, ...) and every
duration in a config uses that same unit.

- :func:`evaluate_token_bucket` replays requests against a bucket holding at
  most ``capacity`` tokens that gains ``refill_tokens`` whole tokens every
  ``refill_interval`` time units.  A fresh bucket starts full at the first
  request.
- :func:`evaluate_fixed_window` replays requests against windows of
  ``window`` time units aligned to timestamp ``0``, each admitting at most
  ``limit`` requests.

Requests are evaluated in chronological order; requests sharing a timestamp
keep their input order.  Each :class:`RateDecision` records the input
``index`` of its request, and decisions are returned in evaluation order.
Both evaluators accept an optional prior state and return the final state, so
a limiter can be evaluated incrementally across batches.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "FixedWindowConfig",
    "FixedWindowState",
    "RateDecision",
    "TokenBucketConfig",
    "TokenBucketState",
    "evaluate_fixed_window",
    "evaluate_token_bucket",
]


def _check_int(name: str, value: object, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


@dataclass(frozen=True)
class TokenBucketConfig:
    """Bucket of ``capacity`` tokens refilled by ``refill_tokens`` per interval."""

    capacity: int
    refill_tokens: int
    refill_interval: int

    def __post_init__(self) -> None:
        _check_int("capacity", self.capacity, 1)
        _check_int("refill_tokens", self.refill_tokens, 1)
        _check_int("refill_interval", self.refill_interval, 1)


@dataclass(frozen=True)
class TokenBucketState:
    """Tokens left and the timestamp of the most recent refill boundary."""

    tokens: int
    last_refill: int

    def __post_init__(self) -> None:
        _check_int("tokens", self.tokens, 0)
        _check_int("last_refill", self.last_refill, 0)


@dataclass(frozen=True)
class FixedWindowConfig:
    """At most ``limit`` requests per ``window`` time units."""

    limit: int
    window: int

    def __post_init__(self) -> None:
        _check_int("limit", self.limit, 1)
        _check_int("window", self.window, 1)


@dataclass(frozen=True)
class FixedWindowState:
    """Start of the current window and the requests admitted within it."""

    window_start: int
    count: int

    def __post_init__(self) -> None:
        _check_int("window_start", self.window_start, 0)
        _check_int("count", self.count, 0)


@dataclass(frozen=True)
class RateDecision:
    """Outcome for one request.

    ``remaining`` is the capacity left after the request; ``retry_after`` is
    the wait until a denied request would be admitted, ``0`` when allowed.
    """

    index: int
    timestamp: int
    allowed: bool
    remaining: int
    retry_after: int


def _ordered_requests(timestamps: Iterable[int], not_before: int) -> list[tuple[int, int]]:
    if isinstance(timestamps, (str, bytes)) or not isinstance(timestamps, Iterable):
        raise TypeError("timestamps must be an iterable of ints")
    requests = [
        (_check_int(f"timestamps[{index}]", value, 0), index)
        for index, value in enumerate(timestamps)
    ]
    requests.sort()
    if requests and requests[0][0] < not_before:
        raise ValueError(
            f"timestamp {requests[0][0]} precedes the prior state at {not_before}"
        )
    return requests


def evaluate_token_bucket(
    timestamps: Iterable[int],
    config: TokenBucketConfig,
    *,
    cost: int = 1,
    state: TokenBucketState | None = None,
) -> tuple[list[RateDecision], TokenBucketState | None]:
    """Replay ``timestamps`` against a token bucket.

    Each request consumes ``cost`` tokens.  Returns the decisions in
    evaluation order and the final bucket state, which is ``state`` unchanged
    (``None`` for a fresh bucket) when there are no requests.
    """
    if not isinstance(config, TokenBucketConfig):
        raise TypeError("config must be a TokenBucketConfig")
    _check_int("cost", cost, 1)
    if cost > config.capacity:
        raise ValueError(f"cost {cost} exceeds bucket capacity {config.capacity}")
    if state is not None:
        if not isinstance(state, TokenBucketState):
            raise TypeError("state must be a TokenBucketState or None")
        if state.tokens > config.capacity:
            raise ValueError(
                f"state tokens {state.tokens} exceed capacity {config.capacity}"
            )

    requests = _ordered_requests(
        timestamps, state.last_refill if state is not None else 0
    )
    if not requests:
        return [], state
    if state is None:
        tokens, last_refill = config.capacity, requests[0][0]
    else:
        tokens, last_refill = state.tokens, state.last_refill

    decisions: list[RateDecision] = []
    for timestamp, index in requests:
        intervals = (timestamp - last_refill) // config.refill_interval
        if intervals:
            tokens = min(config.capacity, tokens + intervals * config.refill_tokens)
            last_refill += intervals * config.refill_interval
        if tokens >= cost:
            tokens -= cost
            retry_after = 0
        else:
            needed = -(-(cost - tokens) // config.refill_tokens)
            retry_after = last_refill + needed * config.refill_interval - timestamp
        decisions.append(
            RateDecision(index, timestamp, retry_after == 0, tokens, retry_after)
        )
    return decisions, TokenBucketState(tokens, last_refill)


def evaluate_fixed_window(
    timestamps: Iterable[int],
    config: FixedWindowConfig,
    *,
    state: FixedWindowState | None = None,
) -> tuple[list[RateDecision], FixedWindowState | None]:
    """Replay ``timestamps`` against fixed windows aligned to timestamp ``0``.

    Returns the decisions in evaluation order and the final window state,
    which is ``state`` unchanged (``None`` when fresh) for no requests.
    """
    if not isinstance(config, FixedWindowConfig):
        raise TypeError("config must be a FixedWindowConfig")
    if state is not None:
        if not isinstance(state, FixedWindowState):
            raise TypeError("state must be a FixedWindowState or None")
        if state.window_start % config.window:
            raise ValueError(
                f"state window_start {state.window_start} is not aligned to "
                f"window {config.window}"
            )
        if state.count > config.limit:
            raise ValueError(f"state count {state.count} exceeds limit {config.limit}")

    requests = _ordered_requests(
        timestamps, state.window_start if state is not None else 0
    )
    if not requests:
        return [], state
    window_start, count = (
        (state.window_start, state.count) if state is not None else (0, 0)
    )

    decisions: list[RateDecision] = []
    for timestamp, index in requests:
        current = timestamp - timestamp % config.window
        if current != window_start:
            window_start, count = current, 0
        if count < config.limit:
            count += 1
            retry_after = 0
        else:
            retry_after = window_start + config.window - timestamp
        decisions.append(
            RateDecision(
                index, timestamp, retry_after == 0, config.limit - count, retry_after
            )
        )
    return decisions, FixedWindowState(window_start, count)
