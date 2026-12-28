"""Deterministic token-bucket and fixed-window rate limiter evaluators.

Pure standard library (variant d28b-163).  Time is an integer tick count
(for example milliseconds) supplied by the caller, so every evaluation is
reproducible and no clock is ever read.

- :func:`token_bucket_step` / :func:`evaluate_token_bucket`: a bucket holds up
  to ``capacity`` tokens and gains ``refill_tokens`` every full
  ``refill_interval`` ticks; a request is allowed when the bucket holds at
  least its ``cost``.
- :func:`fixed_window_step` / :func:`evaluate_fixed_window`: time is split into
  windows ``[k * window, (k + 1) * window)``; a request is allowed when the
  window's running count plus its ``cost`` stays within ``limit``.

Step functions are pure: they take a state and return the next state with a
:class:`RateDecision`.  The ``evaluate_*`` functions fold a sequence of
:class:`RateRequest` values, which must be in non-decreasing timestamp order,
and return one decision per request in input order plus the final state.
Denied requests never change the state.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "FixedWindowConfig",
    "FixedWindowState",
    "RateDecision",
    "RateRequest",
    "TokenBucketConfig",
    "TokenBucketState",
    "evaluate_fixed_window",
    "evaluate_token_bucket",
    "fixed_window_step",
    "token_bucket_step",
]


def _require_int(value: object, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


@dataclass(frozen=True)
class RateRequest:
    """A request arriving at ``timestamp`` that consumes ``cost`` units."""

    timestamp: int
    cost: int = 1

    def __post_init__(self) -> None:
        _require_int(self.timestamp, "timestamp", 0)
        _require_int(self.cost, "cost", 1)


@dataclass(frozen=True)
class RateDecision:
    """Outcome of one request.

    ``remaining`` is the capacity left after the request; ``retry_after`` is
    the number of ticks until the same request could succeed (``0`` when
    allowed).
    """

    timestamp: int
    cost: int
    allowed: bool
    remaining: int
    retry_after: int


@dataclass(frozen=True)
class TokenBucketConfig:
    capacity: int
    refill_tokens: int
    refill_interval: int

    def __post_init__(self) -> None:
        _require_int(self.capacity, "capacity", 1)
        _require_int(self.refill_tokens, "refill_tokens", 1)
        _require_int(self.refill_interval, "refill_interval", 1)


@dataclass(frozen=True)
class TokenBucketState:
    """Tokens held, as of the last refill boundary ``updated_at``."""

    tokens: int
    updated_at: int

    def __post_init__(self) -> None:
        _require_int(self.tokens, "tokens", 0)
        _require_int(self.updated_at, "updated_at", 0)


@dataclass(frozen=True)
class FixedWindowConfig:
    limit: int
    window: int

    def __post_init__(self) -> None:
        _require_int(self.limit, "limit", 1)
        _require_int(self.window, "window", 1)


@dataclass(frozen=True)
class FixedWindowState:
    """Units consumed in the window starting at ``window_start``."""

    window_start: int
    count: int

    def __post_init__(self) -> None:
        _require_int(self.window_start, "window_start", 0)
        _require_int(self.count, "count", 0)


def _check_type(value: object, expected: type, name: str) -> None:
    if not isinstance(value, expected):
        raise ValueError(f"{name} must be a {expected.__name__}, got {value!r}")


def token_bucket_step(
    config: TokenBucketConfig, state: TokenBucketState, request: RateRequest
) -> tuple[TokenBucketState, RateDecision]:
    """Refill ``state`` up to ``request.timestamp`` and try to spend ``request.cost``."""
    _check_type(config, TokenBucketConfig, "config")
    _check_type(state, TokenBucketState, "state")
    _check_type(request, RateRequest, "request")
    if state.tokens > config.capacity:
        raise ValueError(f"tokens {state.tokens} exceed capacity {config.capacity}")
    if request.timestamp < state.updated_at:
        raise ValueError(f"timestamp {request.timestamp} is before state time {state.updated_at}")
    if request.cost > config.capacity:
        raise ValueError(f"cost {request.cost} exceeds capacity {config.capacity}")

    intervals = (request.timestamp - state.updated_at) // config.refill_interval
    tokens = min(config.capacity, state.tokens + intervals * config.refill_tokens)
    refilled = TokenBucketState(tokens, state.updated_at + intervals * config.refill_interval)

    if tokens >= request.cost:
        remaining = tokens - request.cost
        decision = RateDecision(request.timestamp, request.cost, True, remaining, 0)
        return TokenBucketState(remaining, refilled.updated_at), decision

    needed = -(-(request.cost - tokens) // config.refill_tokens)
    retry_after = refilled.updated_at + needed * config.refill_interval - request.timestamp
    return refilled, RateDecision(request.timestamp, request.cost, False, tokens, retry_after)


def fixed_window_step(
    config: FixedWindowConfig, state: FixedWindowState | None, request: RateRequest
) -> tuple[FixedWindowState, RateDecision]:
    """Roll ``state`` into ``request``'s window and try to count ``request.cost``."""
    _check_type(config, FixedWindowConfig, "config")
    if state is not None:
        _check_type(state, FixedWindowState, "state")
    _check_type(request, RateRequest, "request")
    if request.cost > config.limit:
        raise ValueError(f"cost {request.cost} exceeds limit {config.limit}")

    window_start = request.timestamp - request.timestamp % config.window
    if state is None:
        current = FixedWindowState(window_start, 0)
    else:
        if state.window_start % config.window:
            raise ValueError(f"window_start {state.window_start} is not aligned to window {config.window}")
        if state.count > config.limit:
            raise ValueError(f"count {state.count} exceeds limit {config.limit}")
        if window_start < state.window_start:
            raise ValueError(f"timestamp {request.timestamp} is before window {state.window_start}")
        current = state if window_start == state.window_start else FixedWindowState(window_start, 0)

    if current.count + request.cost <= config.limit:
        count = current.count + request.cost
        decision = RateDecision(request.timestamp, request.cost, True, config.limit - count, 0)
        return FixedWindowState(window_start, count), decision

    retry_after = window_start + config.window - request.timestamp
    remaining = config.limit - current.count
    return current, RateDecision(request.timestamp, request.cost, False, remaining, retry_after)


def evaluate_token_bucket(
    config: TokenBucketConfig,
    requests: Iterable[RateRequest],
    *,
    initial: TokenBucketState | None = None,
) -> tuple[list[RateDecision], TokenBucketState | None]:
    """Evaluate ``requests`` in order against a token bucket.

    Without ``initial`` the bucket starts full at the first request's
    timestamp.  The final state is ``initial`` when there are no requests.
    """
    _check_type(config, TokenBucketConfig, "config")
    state = initial
    decisions: list[RateDecision] = []
    for request in requests:
        _check_type(request, RateRequest, "request")
        if state is None:
            state = TokenBucketState(config.capacity, request.timestamp)
        state, decision = token_bucket_step(config, state, request)
        decisions.append(decision)
    return decisions, state


def evaluate_fixed_window(
    config: FixedWindowConfig,
    requests: Iterable[RateRequest],
    *,
    initial: FixedWindowState | None = None,
) -> tuple[list[RateDecision], FixedWindowState | None]:
    """Evaluate ``requests`` in order against a fixed-window counter.

    The final state is ``initial`` when there are no requests.
    """
    _check_type(config, FixedWindowConfig, "config")
    state = initial
    decisions: list[RateDecision] = []
    for request in requests:
        state, decision = fixed_window_step(config, state, request)
        decisions.append(decision)
    return decisions, state
