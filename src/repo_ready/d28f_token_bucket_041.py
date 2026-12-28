"""Deterministic multi-key token bucket rate limiter (variant d28f-041).

Each key owns an independent bucket that holds at most ``capacity`` tokens and
starts full.  Tokens refill at ``refill_amount`` tokens every
``refill_interval_ms`` milliseconds.  A single request may ask for at most
``burst_limit`` tokens (the burst ceiling), which never exceeds ``capacity``.

All arithmetic is exact integer arithmetic: fractional refill progress is kept
in a carry value, so no float rounding ever changes the outcome.  Time is
supplied by the caller as integer milliseconds, so identical call sequences
always produce identical results.  Only the standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Sequence, Tuple, Union

__all__ = [
    "AcquireResult",
    "BucketConfig",
    "BucketState",
    "MultiKeyTokenBucket",
    "TokenBucketError",
    "refill",
    "wait_time_ms",
]


class TokenBucketError(ValueError):
    """Raised when a token bucket input is malformed or out of range."""


def _check_int(name: str, value: object, minimum: int) -> int:
    if type(value) is not int:  # rejects bool, float, str and subclasses
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise TokenBucketError(f"{name} must be >= {minimum}, got {value}")
    return value


@dataclass(frozen=True)
class BucketConfig:
    """Immutable bucket parameters shared by every key of a limiter."""

    capacity: int
    refill_amount: int
    refill_interval_ms: int
    burst_limit: Optional[int] = None

    def __post_init__(self) -> None:
        _check_int("capacity", self.capacity, 1)
        _check_int("refill_amount", self.refill_amount, 1)
        _check_int("refill_interval_ms", self.refill_interval_ms, 1)
        if self.burst_limit is None:
            object.__setattr__(self, "burst_limit", self.capacity)
        else:
            _check_int("burst_limit", self.burst_limit, 1)
            if self.burst_limit > self.capacity:
                raise TokenBucketError(
                    f"burst_limit ({self.burst_limit}) must not exceed "
                    f"capacity ({self.capacity})"
                )


@dataclass(frozen=True)
class BucketState:
    """Stored state of one bucket.

    ``tokens`` is the number of whole tokens available at ``updated_ms``.
    ``carry`` is the unused refill credit, always in ``[0, refill_interval_ms)``
    for the config it was produced with.
    """

    tokens: int
    updated_ms: int
    carry: int = 0

    def __post_init__(self) -> None:
        _check_int("tokens", self.tokens, 0)
        _check_int("updated_ms", self.updated_ms, 0)
        _check_int("carry", self.carry, 0)


@dataclass(frozen=True)
class AcquireResult:
    """Outcome of one acquire attempt."""

    key: str
    allowed: bool
    tokens_remaining: int
    retry_after_ms: int


def _validate_key(key: object) -> str:
    if type(key) is not str:
        raise TypeError(f"key must be a str, got {type(key).__name__}")
    if not key:
        raise TokenBucketError("key must be a non-empty string")
    return key


def _validate_cost(cost: object, config: BucketConfig) -> int:
    value = _check_int("cost", cost, 1)
    if value > config.burst_limit:  # type: ignore[operator]
        raise TokenBucketError(
            f"cost ({value}) exceeds burst_limit ({config.burst_limit})"
        )
    return value


def refill(config: BucketConfig, state: BucketState, now_ms: int) -> BucketState:
    """Return ``state`` brought forward to ``now_ms`` (pure function).

    Raises :class:`TokenBucketError` if ``now_ms`` is earlier than the state's
    ``updated_ms`` (time must never move backwards for a bucket).
    """
    _check_config(config)
    _check_state(state)
    _check_int("now_ms", now_ms, 0)
    if now_ms < state.updated_ms:
        raise TokenBucketError(
            f"now_ms ({now_ms}) is earlier than updated_ms ({state.updated_ms})"
        )
    capacity = config.capacity  # type: ignore[attr-defined]
    if state.tokens >= capacity:
        return BucketState(tokens=capacity, updated_ms=now_ms, carry=0)
    credit = state.carry + (now_ms - state.updated_ms) * config.refill_amount
    added, carry = divmod(credit, config.refill_interval_ms)
    tokens = state.tokens + added
    if tokens >= capacity:
        return BucketState(tokens=capacity, updated_ms=now_ms, carry=0)
    return BucketState(tokens=tokens, updated_ms=now_ms, carry=carry)


def wait_time_ms(config: BucketConfig, state: BucketState, cost: int, now_ms: int) -> int:
    """Milliseconds from ``now_ms`` until ``cost`` tokens are available.

    Returns ``0`` when the request can be served immediately.  The estimate is
    exact: waiting that many milliseconds and then acquiring succeeds, and one
    millisecond less does not.
    """
    _check_config(config)
    cost = _validate_cost(cost, config)
    current = refill(config, state, now_ms)
    if current.tokens >= cost:
        return 0
    needed_credit = (cost - current.tokens) * config.refill_interval_ms - current.carry
    # ceil division; needed_credit is always positive here.
    return -(-needed_credit // config.refill_amount)


def _check_config(config: object) -> None:
    if not isinstance(config, BucketConfig):
        raise TypeError(f"config must be a BucketConfig, got {type(config).__name__}")


def _check_state(state: object) -> None:
    if not isinstance(state, BucketState):
        raise TypeError(f"state must be a BucketState, got {type(state).__name__}")


Request = Tuple[str, int]


class MultiKeyTokenBucket:
    """Independent token buckets keyed by string, sharing one :class:`BucketConfig`."""

    def __init__(self, config: BucketConfig) -> None:
        _check_config(config)
        self._config = config
        self._states: dict[str, BucketState] = {}

    @property
    def config(self) -> BucketConfig:
        return self._config

    def keys(self) -> Tuple[str, ...]:
        """Keys that have been seen, in sorted order."""
        return tuple(sorted(self._states))

    def state(self, key: str) -> Optional[BucketState]:
        """Stored (not refilled) state for ``key``, or ``None`` if unseen."""
        _validate_key(key)
        return self._states.get(key)

    def available(self, key: str, now_ms: int) -> int:
        """Whole tokens available for ``key`` at ``now_ms`` without consuming."""
        _validate_key(key)
        _check_int("now_ms", now_ms, 0)
        return self._refreshed(key, now_ms).tokens

    def wait_time_ms(self, key: str, cost: int, now_ms: int) -> int:
        """Estimated wait until ``cost`` tokens can be acquired for ``key``."""
        _validate_key(key)
        _check_int("now_ms", now_ms, 0)
        cost = _validate_cost(cost, self._config)
        return wait_time_ms(self._config, self._refreshed(key, now_ms), cost, now_ms)

    def acquire(self, key: str, cost: int = 1, now_ms: int = 0) -> AcquireResult:
        """Try to take ``cost`` tokens from ``key`` at ``now_ms``.

        On success the tokens are removed.  On failure nothing is consumed and
        ``retry_after_ms`` holds the wait estimate.
        """
        _validate_key(key)
        _check_int("now_ms", now_ms, 0)
        cost = _validate_cost(cost, self._config)
        return self._acquire_validated(key, cost, now_ms)

    def acquire_many(
        self, requests: Union[Sequence[Request], Iterable[Request]], now_ms: int
    ) -> Tuple[AcquireResult, ...]:
        """Apply ``(key, cost)`` requests in order, all at ``now_ms``.

        Every record is validated before any bucket changes, so a malformed
        record leaves the limiter untouched.  An empty sequence returns an
        empty tuple.  A key appearing several times is charged in order.
        """
        if isinstance(requests, (str, bytes)) or not isinstance(requests, (list, tuple)):
            raise TypeError("requests must be a list or tuple of (key, cost) pairs")
        _check_int("now_ms", now_ms, 0)
        checked: list[Request] = []
        for index, record in enumerate(requests):
            if type(record) is not tuple or len(record) != 2:
                raise TypeError(f"requests[{index}] must be a (key, cost) tuple")
            key = _validate_key(record[0])
            cost = _validate_cost(record[1], self._config)
            checked.append((key, cost))
        return tuple(self._acquire_validated(k, c, now_ms) for k, c in checked)

    def _refreshed(self, key: str, now_ms: int) -> BucketState:
        state = self._states.get(key)
        if state is None:
            return BucketState(tokens=self._config.capacity, updated_ms=now_ms, carry=0)
        return refill(self._config, state, now_ms)

    def _acquire_validated(self, key: str, cost: int, now_ms: int) -> AcquireResult:
        current = self._refreshed(key, now_ms)
        if current.tokens >= cost:
            after = BucketState(
                tokens=current.tokens - cost,
                updated_ms=current.updated_ms,
                carry=current.carry,
            )
            self._states[key] = after
            return AcquireResult(key, True, after.tokens, 0)
        self._states[key] = current
        wait = wait_time_ms(self._config, current, cost, now_ms)
        return AcquireResult(key, False, current.tokens, wait)
