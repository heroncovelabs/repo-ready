"""Deterministic token-bucket and fixed-window rate limiter evaluators.

Both limiters are pure functions over immutable state: an ``evaluate_*``
call takes a config, the previous state (or ``None`` for a fresh limiter), the
current time and a request cost, and returns a :class:`RateDecision` together
with the next state.  Nothing reads a clock and all arithmetic is on integers,
so the same inputs always produce the same outputs.

Times are non-negative integer ticks (for example seconds or milliseconds; the
unit is up to the caller).  Time may not move backwards relative to a state.

* Token bucket: the bucket holds up to ``capacity`` tokens and gains
  ``refill_tokens`` every whole ``refill_interval`` ticks.  A request is allowed
  when at least ``cost`` tokens are available.
* Fixed window: time is split into windows ``[k * window, (k + 1) * window)``
  and at most ``limit`` cost units are allowed per window.

The ``replay_*`` helpers evaluate a batch of request timestamps in ascending
time order, whatever their input order, starting from a fresh limiter.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass


class RateWindowError(ValueError):
    """Raised for malformed configs, states, times or costs."""


def _require_int(name: str, value: object, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise RateWindowError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise RateWindowError(f"{name} must be >= {minimum}, got {value}")
    return value


@dataclass(frozen=True)
class RateDecision:
    """Outcome of one request.

    ``remaining`` is the capacity left after the request (unchanged when the
    request is denied).  ``retry_after`` is the number of ticks until a request
    of the same cost could succeed; it is ``0`` when the request was allowed.
    """

    allowed: bool
    remaining: int
    retry_after: int


@dataclass(frozen=True)
class TokenBucketConfig:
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


def _check_type(name: str, value: object, expected: type) -> None:
    if not isinstance(value, expected):
        raise RateWindowError(
            f"{name} must be a {expected.__name__}, got {type(value).__name__}"
        )


def _check_cost(cost: object, maximum: int) -> int:
    _require_int("cost", cost, 1)
    if cost > maximum:
        raise RateWindowError(f"cost {cost} exceeds maximum {maximum}")
    return cost


def refill_token_bucket(
    config: TokenBucketConfig, state: TokenBucketState | None, now: int
) -> TokenBucketState:
    """Return ``state`` with all whole refill intervals up to ``now`` applied.

    A ``None`` state is a full bucket at ``now``.  Partial interval progress is
    kept, except that a full bucket does not bank progress toward a refill.
    """
    _check_type("config", config, TokenBucketConfig)
    _require_int("now", now, 0)
    if state is None:
        return TokenBucketState(tokens=config.capacity, last_refill=now)
    _check_type("state", state, TokenBucketState)
    if state.tokens > config.capacity:
        raise RateWindowError(
            f"state tokens {state.tokens} exceed capacity {config.capacity}"
        )
    if now < state.last_refill:
        raise RateWindowError(
            f"now {now} is before state last_refill {state.last_refill}"
        )
    intervals = (now - state.last_refill) // config.refill_interval
    tokens = state.tokens + intervals * config.refill_tokens
    if tokens >= config.capacity:
        return TokenBucketState(tokens=config.capacity, last_refill=now)
    return TokenBucketState(
        tokens=tokens,
        last_refill=state.last_refill + intervals * config.refill_interval,
    )


def evaluate_token_bucket(
    config: TokenBucketConfig,
    state: TokenBucketState | None,
    now: int,
    cost: int = 1,
) -> tuple[RateDecision, TokenBucketState]:
    """Evaluate one request of ``cost`` tokens at ``now``.

    Returns the decision and the next state.  ``cost`` must be between 1 and
    the bucket capacity, since a larger request could never succeed.
    """
    refilled = refill_token_bucket(config, state, now)
    _check_cost(cost, config.capacity)
    if refilled.tokens >= cost:
        remaining = refilled.tokens - cost
        next_state = TokenBucketState(tokens=remaining, last_refill=refilled.last_refill)
        return RateDecision(allowed=True, remaining=remaining, retry_after=0), next_state
    deficit = cost - refilled.tokens
    intervals_needed = -(-deficit // config.refill_tokens)
    ready_at = refilled.last_refill + intervals_needed * config.refill_interval
    decision = RateDecision(
        allowed=False, remaining=refilled.tokens, retry_after=ready_at - now
    )
    return decision, refilled


def evaluate_fixed_window(
    config: FixedWindowConfig,
    state: FixedWindowState | None,
    now: int,
    cost: int = 1,
) -> tuple[RateDecision, FixedWindowState]:
    """Evaluate one request of ``cost`` units at ``now``.

    Returns the decision and the next state.  ``cost`` must be between 1 and
    the window limit, since a larger request could never succeed.
    """
    _check_type("config", config, FixedWindowConfig)
    _require_int("now", now, 0)
    _check_cost(cost, config.limit)
    window_start = now - now % config.window
    count = 0
    if state is not None:
        _check_type("state", state, FixedWindowState)
        if state.window_start % config.window:
            raise RateWindowError(
                f"state window_start {state.window_start} is not aligned to "
                f"window {config.window}"
            )
        if state.count > config.limit:
            raise RateWindowError(
                f"state count {state.count} exceeds limit {config.limit}"
            )
        if now < state.window_start:
            raise RateWindowError(
                f"now {now} is before state window_start {state.window_start}"
            )
        if state.window_start == window_start:
            count = state.count
    if count + cost <= config.limit:
        count += cost
        decision = RateDecision(
            allowed=True, remaining=config.limit - count, retry_after=0
        )
    else:
        decision = RateDecision(
            allowed=False,
            remaining=config.limit - count,
            retry_after=window_start + config.window - now,
        )
    return decision, FixedWindowState(window_start=window_start, count=count)


def _sorted_times(timestamps: Iterable[int]) -> list[int]:
    if isinstance(timestamps, (str, bytes)) or not isinstance(timestamps, Iterable):
        raise RateWindowError("timestamps must be an iterable of ints")
    times = list(timestamps)
    for index, value in enumerate(times):
        _require_int(f"timestamps[{index}]", value, 0)
    return sorted(times)


def replay_token_bucket(
    config: TokenBucketConfig, timestamps: Iterable[int], cost: int = 1
) -> tuple[tuple[int, RateDecision], ...]:
    """Evaluate requests at ``timestamps`` against a fresh, full bucket.

    Returns ``(timestamp, decision)`` pairs in ascending time order.
    """
    _check_type("config", config, TokenBucketConfig)
    _check_cost(cost, config.capacity)
    results: list[tuple[int, RateDecision]] = []
    state: TokenBucketState | None = None
    for now in _sorted_times(timestamps):
        decision, state = evaluate_token_bucket(config, state, now, cost)
        results.append((now, decision))
    return tuple(results)


def replay_fixed_window(
    config: FixedWindowConfig, timestamps: Iterable[int], cost: int = 1
) -> tuple[tuple[int, RateDecision], ...]:
    """Evaluate requests at ``timestamps`` against a fresh fixed window.

    Returns ``(timestamp, decision)`` pairs in ascending time order.
    """
    _check_type("config", config, FixedWindowConfig)
    _check_cost(cost, config.limit)
    results: list[tuple[int, RateDecision]] = []
    state: FixedWindowState | None = None
    for now in _sorted_times(timestamps):
        decision, state = evaluate_fixed_window(config, state, now, cost)
        results.append((now, decision))
    return tuple(results)
