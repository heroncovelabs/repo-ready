"""Deterministic token-bucket and fixed-window rate limiter evaluators.

Both limiters are pure functions over immutable state: each ``*_step``
function takes a config, the current state, a timestamp and a request cost,
and returns a :class:`RateDecision` together with the next state.  The
``evaluate_*`` helpers replay a sequence of timestamps in order and collect
every decision.

All quantities are integers (timestamps are abstract ticks, e.g.
milliseconds), so results never depend on floating-point rounding.  Inputs
are validated strictly: booleans are rejected where integers are expected,
timestamps must be non-negative and must never move backwards, and a request
can never cost more than the limiter could ever allow.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass


class RateWindowError(ValueError):
    """Raised for malformed configs, states, timestamps or costs."""


def _require_int(name: str, value: object, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise RateWindowError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise RateWindowError(f"{name} must be >= {minimum}, got {value}")
    return value


@dataclass(frozen=True)
class RateDecision:
    """Outcome of one request.

    ``remaining`` is the capacity left after the request; ``retry_after`` is
    the number of ticks until a denied request of the same cost could
    succeed, and ``0`` when the request was allowed.
    """

    timestamp: int
    allowed: bool
    remaining: int
    retry_after: int


@dataclass(frozen=True)
class TokenBucketConfig:
    """A bucket holding up to ``capacity`` tokens, gaining ``refill_tokens``
    every ``refill_interval`` ticks."""

    capacity: int
    refill_tokens: int
    refill_interval: int

    def __post_init__(self) -> None:
        _require_int("capacity", self.capacity, 1)
        _require_int("refill_tokens", self.refill_tokens, 1)
        _require_int("refill_interval", self.refill_interval, 1)


@dataclass(frozen=True)
class TokenBucketState:
    """Tokens available as of ``last_refill``, the last refill boundary."""

    tokens: int
    last_refill: int

    def __post_init__(self) -> None:
        _require_int("tokens", self.tokens, 0)
        _require_int("last_refill", self.last_refill, 0)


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
    """Cost consumed so far in the window starting at ``window_start``."""

    window_start: int
    count: int

    def __post_init__(self) -> None:
        _require_int("window_start", self.window_start, 0)
        _require_int("count", self.count, 0)


@dataclass(frozen=True)
class TokenBucketResult:
    decisions: tuple[RateDecision, ...]
    state: TokenBucketState | None


@dataclass(frozen=True)
class FixedWindowResult:
    decisions: tuple[RateDecision, ...]
    state: FixedWindowState | None


def _check_type(name: str, value: object, expected: type) -> None:
    if not isinstance(value, expected):
        raise RateWindowError(
            f"{name} must be a {expected.__name__}, got {type(value).__name__}"
        )


def _require_timestamp(now: object, previous: int) -> int:
    _require_int("timestamp", now, 0)
    if now < previous:
        raise RateWindowError(f"timestamp {now} is earlier than {previous}")
    return now


def token_bucket_step(
    config: TokenBucketConfig,
    state: TokenBucketState | None,
    now: int,
    cost: int = 1,
) -> tuple[RateDecision, TokenBucketState]:
    """Evaluate one request against a token bucket.

    A ``None`` state means a full bucket first seen at ``now``.
    """
    _check_type("config", config, TokenBucketConfig)
    if state is None:
        _require_int("timestamp", now, 0)
        state = TokenBucketState(tokens=config.capacity, last_refill=now)
    _check_type("state", state, TokenBucketState)
    if state.tokens > config.capacity:
        raise RateWindowError(
            f"state tokens {state.tokens} exceed capacity {config.capacity}"
        )
    now = _require_timestamp(now, state.last_refill)
    _require_int("cost", cost, 1)
    if cost > config.capacity:
        raise RateWindowError(f"cost {cost} exceeds capacity {config.capacity}")

    intervals = (now - state.last_refill) // config.refill_interval
    tokens = min(config.capacity, state.tokens + intervals * config.refill_tokens)
    last_refill = state.last_refill + intervals * config.refill_interval

    if cost <= tokens:
        tokens -= cost
        decision = RateDecision(now, True, tokens, 0)
    else:
        needed = -(-(cost - tokens) // config.refill_tokens)
        retry_after = last_refill + needed * config.refill_interval - now
        decision = RateDecision(now, False, tokens, retry_after)
    return decision, TokenBucketState(tokens=tokens, last_refill=last_refill)


def fixed_window_step(
    config: FixedWindowConfig,
    state: FixedWindowState | None,
    now: int,
    cost: int = 1,
) -> tuple[RateDecision, FixedWindowState]:
    """Evaluate one request against a fixed window aligned to multiples of
    ``config.window``.  A ``None`` state means no prior requests."""
    _check_type("config", config, FixedWindowConfig)
    if state is not None:
        _check_type("state", state, FixedWindowState)
        if state.window_start % config.window:
            raise RateWindowError(
                f"window_start {state.window_start} is not aligned to {config.window}"
            )
        if state.count > config.limit:
            raise RateWindowError(
                f"state count {state.count} exceeds limit {config.limit}"
            )
    now = _require_timestamp(now, 0 if state is None else state.window_start)
    _require_int("cost", cost, 1)
    if cost > config.limit:
        raise RateWindowError(f"cost {cost} exceeds limit {config.limit}")

    window_start = now - now % config.window
    same_window = state is not None and state.window_start == window_start
    count = state.count if same_window else 0

    if count + cost <= config.limit:
        count += cost
        decision = RateDecision(now, True, config.limit - count, 0)
    else:
        retry_after = window_start + config.window - now
        decision = RateDecision(now, False, config.limit - count, retry_after)
    return decision, FixedWindowState(window_start=window_start, count=count)


def _as_timestamps(timestamps: Iterable[int]) -> tuple[int, ...]:
    if isinstance(timestamps, (str, bytes)) or not isinstance(timestamps, Iterable):
        raise RateWindowError("timestamps must be an iterable of ints")
    result = tuple(timestamps)
    previous = 0
    for now in result:
        previous = _require_timestamp(now, previous)
    return result


def evaluate_token_bucket(
    config: TokenBucketConfig,
    timestamps: Iterable[int],
    state: TokenBucketState | None = None,
    cost: int = 1,
) -> TokenBucketResult:
    """Replay ``timestamps`` (non-decreasing) through a token bucket."""
    _check_type("config", config, TokenBucketConfig)
    _require_int("cost", cost, 1)
    decisions: list[RateDecision] = []
    for now in _as_timestamps(timestamps):
        decision, state = token_bucket_step(config, state, now, cost)
        decisions.append(decision)
    return TokenBucketResult(decisions=tuple(decisions), state=state)


def evaluate_fixed_window(
    config: FixedWindowConfig,
    timestamps: Iterable[int],
    state: FixedWindowState | None = None,
    cost: int = 1,
) -> FixedWindowResult:
    """Replay ``timestamps`` (non-decreasing) through a fixed window."""
    _check_type("config", config, FixedWindowConfig)
    _require_int("cost", cost, 1)
    decisions: list[RateDecision] = []
    for now in _as_timestamps(timestamps):
        decision, state = fixed_window_step(config, state, now, cost)
        decisions.append(decision)
    return FixedWindowResult(decisions=tuple(decisions), state=state)
