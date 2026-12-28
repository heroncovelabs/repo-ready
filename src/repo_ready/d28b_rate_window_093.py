"""Deterministic token-bucket and fixed-window rate limiter evaluators.

Variant d28b-093.  Both evaluators replay a sequence of :class:`RateRequest`
values (a timestamp in seconds plus an integer cost) against a limiter
configuration and report, per request, whether it was admitted.

Requests are processed in timestamp order; requests sharing a timestamp keep
their input order, so the outcome never depends on sort stability or hashing.
Each decision carries the request's original ``index`` so callers can map
results back to their input.  An empty request sequence yields an empty
report.  Malformed configuration or request values raise ``TypeError`` (wrong
type) or ``ValueError`` (out-of-range value); booleans are never accepted as
numbers.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

__all__ = [
    "FixedWindowConfig",
    "FixedWindowDecision",
    "FixedWindowReport",
    "RateRequest",
    "TokenBucketConfig",
    "TokenBucketDecision",
    "TokenBucketReport",
    "TokenBucketState",
    "evaluate_fixed_window",
    "evaluate_token_bucket",
]


def _require_int(name: str, value: object, *, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")


def _require_number(name: str, value: object, *, positive: bool = False) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if positive and value <= 0:
        raise ValueError(f"{name} must be > 0")
    if not positive and value < 0:
        raise ValueError(f"{name} must be >= 0")


@dataclass(frozen=True)
class RateRequest:
    """A request arriving at ``timestamp`` seconds and consuming ``cost`` units."""

    timestamp: float
    cost: int = 1

    def __post_init__(self) -> None:
        _require_number("timestamp", self.timestamp)
        _require_int("cost", self.cost, minimum=1)


@dataclass(frozen=True)
class TokenBucketConfig:
    """Bucket holding at most ``capacity`` tokens, refilled at ``refill_rate``/s."""

    capacity: int
    refill_rate: float

    def __post_init__(self) -> None:
        _require_int("capacity", self.capacity, minimum=1)
        _require_number("refill_rate", self.refill_rate)


@dataclass(frozen=True)
class TokenBucketState:
    """Token count observed at ``updated_at`` seconds."""

    tokens: float
    updated_at: float

    def __post_init__(self) -> None:
        _require_number("tokens", self.tokens)
        _require_number("updated_at", self.updated_at)


@dataclass(frozen=True)
class TokenBucketDecision:
    """Outcome for one request; ``remaining`` is the token count afterwards."""

    index: int
    timestamp: float
    cost: int
    allowed: bool
    remaining: float


@dataclass(frozen=True)
class TokenBucketReport:
    """Result of :func:`evaluate_token_bucket`, decisions in processing order."""

    decisions: tuple[TokenBucketDecision, ...]
    allowed: int
    denied: int
    final_state: TokenBucketState


@dataclass(frozen=True)
class FixedWindowConfig:
    """Admit at most ``limit`` cost units per aligned window of ``window_s`` seconds."""

    limit: int
    window_s: float

    def __post_init__(self) -> None:
        _require_int("limit", self.limit, minimum=1)
        _require_number("window_s", self.window_s, positive=True)


@dataclass(frozen=True)
class FixedWindowDecision:
    """Outcome for one request; ``remaining`` is the window budget afterwards."""

    index: int
    timestamp: float
    cost: int
    allowed: bool
    window_start: float
    remaining: int


@dataclass(frozen=True)
class FixedWindowReport:
    """Result of :func:`evaluate_fixed_window`, decisions in processing order."""

    decisions: tuple[FixedWindowDecision, ...]
    allowed: int
    denied: int


def _ordered(requests: Sequence[RateRequest]) -> list[tuple[int, RateRequest]]:
    if isinstance(requests, (str, bytes)) or not isinstance(requests, Sequence):
        raise TypeError("requests must be a sequence of RateRequest")
    for request in requests:
        if not isinstance(request, RateRequest):
            raise TypeError("requests must contain only RateRequest values")
    return sorted(enumerate(requests), key=lambda item: (item[1].timestamp, item[0]))


def evaluate_token_bucket(
    config: TokenBucketConfig,
    requests: Sequence[RateRequest],
    *,
    initial_state: TokenBucketState | None = None,
) -> TokenBucketReport:
    """Replay ``requests`` against a token bucket.

    Without ``initial_state`` the bucket starts full at the first request's
    timestamp (or at ``0`` when there are no requests).  Tokens refill
    continuously and are capped at ``config.capacity``.  A request is admitted
    when the bucket holds at least ``cost`` tokens, which are then removed.
    """
    if not isinstance(config, TokenBucketConfig):
        raise TypeError("config must be a TokenBucketConfig")
    ordered = _ordered(requests)
    if initial_state is None:
        start = ordered[0][1].timestamp if ordered else 0.0
        state = TokenBucketState(float(config.capacity), float(start))
    elif not isinstance(initial_state, TokenBucketState):
        raise TypeError("initial_state must be a TokenBucketState")
    elif initial_state.tokens > config.capacity:
        raise ValueError("initial_state.tokens must not exceed capacity")
    else:
        state = initial_state

    tokens = float(state.tokens)
    updated_at = float(state.updated_at)
    decisions: list[TokenBucketDecision] = []
    for index, request in ordered:
        if request.timestamp < updated_at:
            raise ValueError("requests must not precede initial_state.updated_at")
        elapsed = request.timestamp - updated_at
        tokens = min(float(config.capacity), tokens + elapsed * config.refill_rate)
        updated_at = float(request.timestamp)
        allowed = tokens >= request.cost
        if allowed:
            tokens -= request.cost
        decisions.append(
            TokenBucketDecision(index, request.timestamp, request.cost, allowed, tokens)
        )

    admitted = sum(1 for decision in decisions if decision.allowed)
    return TokenBucketReport(
        decisions=tuple(decisions),
        allowed=admitted,
        denied=len(decisions) - admitted,
        final_state=TokenBucketState(tokens, updated_at),
    )


def evaluate_fixed_window(
    config: FixedWindowConfig, requests: Sequence[RateRequest]
) -> FixedWindowReport:
    """Replay ``requests`` against a fixed-window counter.

    Windows are aligned to multiples of ``config.window_s`` starting at ``0``;
    a timestamp exactly on a boundary belongs to the window it starts.  A
    request is admitted when its cost fits in the window's remaining budget.
    """
    if not isinstance(config, FixedWindowConfig):
        raise TypeError("config must be a FixedWindowConfig")
    decisions: list[FixedWindowDecision] = []
    current_window: int | None = None
    used = 0
    for index, request in _ordered(requests):
        window = math.floor(request.timestamp / config.window_s)
        if window != current_window:
            current_window = window
            used = 0
        allowed = used + request.cost <= config.limit
        if allowed:
            used += request.cost
        decisions.append(
            FixedWindowDecision(
                index=index,
                timestamp=request.timestamp,
                cost=request.cost,
                allowed=allowed,
                window_start=float(window * config.window_s),
                remaining=config.limit - used,
            )
        )

    admitted = sum(1 for decision in decisions if decision.allowed)
    return FixedWindowReport(
        decisions=tuple(decisions), allowed=admitted, denied=len(decisions) - admitted
    )
