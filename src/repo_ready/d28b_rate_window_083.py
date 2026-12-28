"""Deterministic token-bucket and fixed-window rate limiter evaluators.

Pure standard library.  Both evaluators replay a batch of :class:`Request`
objects against a limiter configuration and return one :class:`Decision` per
request together with the limiter state after the last request.

All quantities are integers so that results are exact and reproducible:

- timestamps are non-negative integer ticks (for example epoch seconds);
- a request ``cost`` is a positive integer number of tokens or slots.

Requests are evaluated in chronological order; requests sharing a timestamp
keep their input order.  Each decision records the request's original
``index`` so callers can map results back to their input.

Token bucket: the bucket holds at most ``capacity`` tokens and gains
``refill_tokens`` for every full ``refill_interval`` ticks elapsed.  Without an
initial state it starts full at the first request's timestamp.

Fixed window: time is split into windows of ``window`` ticks aligned to tick
zero, and each window admits requests totalling at most ``limit``.

Denied requests consume nothing.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "Decision",
    "FixedWindowConfig",
    "FixedWindowResult",
    "FixedWindowState",
    "Request",
    "TokenBucketConfig",
    "TokenBucketResult",
    "TokenBucketState",
    "evaluate_fixed_window",
    "evaluate_token_bucket",
]


def _check_int(name: str, value: object, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")


@dataclass(frozen=True)
class Request:
    """A request arriving at ``timestamp`` that needs ``cost`` units."""

    timestamp: int
    cost: int = 1

    def __post_init__(self) -> None:
        _check_int("timestamp", self.timestamp, 0)
        _check_int("cost", self.cost, 1)


@dataclass(frozen=True)
class Decision:
    """Outcome for one request; ``remaining`` is capacity left afterwards."""

    index: int
    timestamp: int
    cost: int
    allowed: bool
    remaining: int


@dataclass(frozen=True)
class TokenBucketConfig:
    capacity: int
    refill_tokens: int
    refill_interval: int

    def __post_init__(self) -> None:
        _check_int("capacity", self.capacity, 1)
        _check_int("refill_tokens", self.refill_tokens, 1)
        _check_int("refill_interval", self.refill_interval, 1)


@dataclass(frozen=True)
class TokenBucketState:
    """Tokens available, last refilled at tick ``updated_at``."""

    tokens: int
    updated_at: int

    def __post_init__(self) -> None:
        _check_int("tokens", self.tokens, 0)
        _check_int("updated_at", self.updated_at, 0)


@dataclass(frozen=True)
class TokenBucketResult:
    """Decisions in evaluation order; ``state`` is ``None`` only if nothing ran."""

    decisions: tuple[Decision, ...]
    state: TokenBucketState | None


@dataclass(frozen=True)
class FixedWindowConfig:
    limit: int
    window: int

    def __post_init__(self) -> None:
        _check_int("limit", self.limit, 1)
        _check_int("window", self.window, 1)


@dataclass(frozen=True)
class FixedWindowState:
    """Units ``used`` in the window starting at tick ``window_start``."""

    window_start: int
    used: int

    def __post_init__(self) -> None:
        _check_int("window_start", self.window_start, 0)
        _check_int("used", self.used, 0)


@dataclass(frozen=True)
class FixedWindowResult:
    """Decisions in evaluation order; ``state`` is ``None`` only if nothing ran."""

    decisions: tuple[Decision, ...]
    state: FixedWindowState | None


def _ordered(requests: Iterable[Request]) -> list[tuple[int, Request]]:
    if isinstance(requests, (str, bytes)):
        raise TypeError("requests must be an iterable of Request objects")
    indexed = list(enumerate(requests))
    for index, request in indexed:
        if not isinstance(request, Request):
            raise TypeError(
                f"requests[{index}] must be a Request, got {type(request).__name__}"
            )
    return sorted(indexed, key=lambda pair: (pair[1].timestamp, pair[0]))


def evaluate_token_bucket(
    config: TokenBucketConfig,
    requests: Iterable[Request],
    initial: TokenBucketState | None = None,
) -> TokenBucketResult:
    """Replay ``requests`` against a token bucket described by ``config``."""
    if not isinstance(config, TokenBucketConfig):
        raise TypeError("config must be a TokenBucketConfig")
    if initial is not None:
        if not isinstance(initial, TokenBucketState):
            raise TypeError("initial must be a TokenBucketState or None")
        if initial.tokens > config.capacity:
            raise ValueError(
                f"initial tokens {initial.tokens} exceed capacity {config.capacity}"
            )
    ordered = _ordered(requests)
    if initial is not None and ordered and ordered[0][1].timestamp < initial.updated_at:
        raise ValueError("requests must not precede the initial state's updated_at")

    state = initial
    decisions: list[Decision] = []
    for index, request in ordered:
        if state is None:
            tokens, updated_at = config.capacity, request.timestamp
        else:
            intervals = (request.timestamp - state.updated_at) // config.refill_interval
            tokens = min(config.capacity, state.tokens + intervals * config.refill_tokens)
            updated_at = state.updated_at + intervals * config.refill_interval
            if tokens == config.capacity:
                updated_at = request.timestamp
        allowed = request.cost <= tokens
        if allowed:
            tokens -= request.cost
        state = TokenBucketState(tokens=tokens, updated_at=updated_at)
        decisions.append(
            Decision(index, request.timestamp, request.cost, allowed, tokens)
        )
    return TokenBucketResult(decisions=tuple(decisions), state=state)


def evaluate_fixed_window(
    config: FixedWindowConfig,
    requests: Iterable[Request],
    initial: FixedWindowState | None = None,
) -> FixedWindowResult:
    """Replay ``requests`` against a fixed-window limiter described by ``config``."""
    if not isinstance(config, FixedWindowConfig):
        raise TypeError("config must be a FixedWindowConfig")
    if initial is not None:
        if not isinstance(initial, FixedWindowState):
            raise TypeError("initial must be a FixedWindowState or None")
        if initial.window_start % config.window:
            raise ValueError("initial window_start must be aligned to the window size")
        if initial.used > config.limit:
            raise ValueError(f"initial used {initial.used} exceeds limit {config.limit}")
    ordered = _ordered(requests)
    if initial is not None and ordered and ordered[0][1].timestamp < initial.window_start:
        raise ValueError("requests must not precede the initial state's window_start")

    state = initial
    decisions: list[Decision] = []
    for index, request in ordered:
        window_start = request.timestamp - request.timestamp % config.window
        used = state.used if state is not None and state.window_start == window_start else 0
        allowed = used + request.cost <= config.limit
        if allowed:
            used += request.cost
        state = FixedWindowState(window_start=window_start, used=used)
        decisions.append(
            Decision(index, request.timestamp, request.cost, allowed, config.limit - used)
        )
    return FixedWindowResult(decisions=tuple(decisions), state=state)
