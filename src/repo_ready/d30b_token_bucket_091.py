"""Deterministic multi-key token bucket rate limiter with burst ceilings.

Pure standard library.  Time is injected by the caller as a non-negative
number of seconds, so results never depend on the wall clock.

- :class:`TokenBucketConfig` holds the burst ``capacity`` (a whole number of
  tokens, the burst ceiling) and the ``refill_rate`` in tokens per second.
- :func:`refill` applies the refill math: after ``elapsed`` seconds the level
  grows by ``elapsed * refill_rate`` and is clipped to ``capacity``.
- :func:`wait_time_seconds` estimates how long until ``requested`` tokens are
  available from a given level.
- :class:`MultiKeyTokenBucket` keeps one independent bucket per key.  A key's
  bucket starts full the first time it is seen.

Time must not run backwards for a key.  Invalid arguments raise
:class:`TypeError` for the wrong type and :class:`ValueError` for a wrong value.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "AcquireRequest",
    "AcquireResult",
    "BucketState",
    "MultiKeyTokenBucket",
    "TokenBucketConfig",
    "refill",
    "wait_time_seconds",
]


def _check_number(value: object, name: str) -> float:
    """Return ``value`` as a finite float, rejecting bools and non-numbers."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} is too large to be finite") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _check_time(value: object, name: str) -> float:
    number = _check_number(value, name)
    if number < 0:
        raise ValueError(f"{name} must be >= 0")
    return number


def _check_tokens(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 1:
        raise ValueError(f"{name} must be >= 1")
    return value


def _check_key(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")
    if not value:
        raise ValueError(f"{name} must not be empty")
    return value


@dataclass(frozen=True)
class TokenBucketConfig:
    """Burst ceiling and refill rate of one bucket."""

    capacity: int
    refill_rate: float

    def __post_init__(self) -> None:
        _check_tokens(self.capacity, "capacity")
        rate = _check_number(self.refill_rate, "refill_rate")
        if rate <= 0:
            raise ValueError("refill_rate must be > 0")
        object.__setattr__(self, "refill_rate", rate)


@dataclass(frozen=True)
class BucketState:
    """Token level of a bucket and the time it was last brought up to date."""

    tokens: float
    updated_at: float


@dataclass(frozen=True)
class AcquireResult:
    """Outcome of one acquire attempt.

    ``remaining`` is the level after the attempt.  ``retry_after`` is the
    estimated wait in seconds before the request could succeed; it is ``0.0``
    when the request was allowed.
    """

    key: str
    allowed: bool
    remaining: float
    retry_after: float


@dataclass(frozen=True)
class AcquireRequest:
    """One record for :meth:`MultiKeyTokenBucket.consume_batch`."""

    key: str
    now: float
    tokens: int = 1

    def __post_init__(self) -> None:
        _check_key(self.key, "key")
        _check_time(self.now, "now")
        _check_tokens(self.tokens, "tokens")


def refill(state: BucketState, config: TokenBucketConfig, now: float) -> BucketState:
    """Return ``state`` brought up to ``now`` under ``config``."""
    if not isinstance(state, BucketState):
        raise TypeError("state must be a BucketState")
    if not isinstance(config, TokenBucketConfig):
        raise TypeError("config must be a TokenBucketConfig")
    current = _check_time(now, "now")
    if current < state.updated_at:
        raise ValueError("now must not be earlier than the last update")
    elapsed = current - state.updated_at
    level = min(float(config.capacity), state.tokens + elapsed * config.refill_rate)
    return BucketState(tokens=level, updated_at=current)


def wait_time_seconds(available: float, requested: int, refill_rate: float) -> float:
    """Seconds until ``requested`` tokens are available from ``available``.

    Returns ``0.0`` when enough tokens are already present.
    """
    level = _check_number(available, "available")
    needed = _check_tokens(requested, "requested")
    rate = _check_number(refill_rate, "refill_rate")
    if rate <= 0:
        raise ValueError("refill_rate must be > 0")
    if level >= needed:
        return 0.0
    return (needed - level) / rate


class MultiKeyTokenBucket:
    """Independent token buckets keyed by string, with per-key overrides."""

    def __init__(
        self,
        default: TokenBucketConfig,
        overrides: Mapping[str, TokenBucketConfig] | None = None,
    ) -> None:
        if not isinstance(default, TokenBucketConfig):
            raise TypeError("default must be a TokenBucketConfig")
        if overrides is None:
            overrides = {}
        if not isinstance(overrides, Mapping):
            raise TypeError("overrides must be a mapping of key to TokenBucketConfig")
        checked: dict[str, TokenBucketConfig] = {}
        for key, config in overrides.items():
            _check_key(key, "override key")
            if not isinstance(config, TokenBucketConfig):
                raise TypeError(f"override for {key!r} must be a TokenBucketConfig")
            checked[key] = config
        self._default = default
        self._overrides = checked
        self._states: dict[str, BucketState] = {}

    def config_for(self, key: str) -> TokenBucketConfig:
        """Return the config that applies to ``key``."""
        _check_key(key, "key")
        return self._overrides.get(key, self._default)

    def keys(self) -> tuple[str, ...]:
        """Keys that have a bucket, in sorted order."""
        return tuple(sorted(self._states))

    def snapshot(self) -> tuple[tuple[str, BucketState], ...]:
        """(key, state) pairs for every bucket, sorted by key."""
        return tuple((key, self._states[key]) for key in sorted(self._states))

    def available(self, key: str, now: float) -> float:
        """Tokens available for ``key`` at ``now``, without consuming any."""
        return self._current(key, now).tokens

    def wait_time(self, key: str, now: float, tokens: int = 1) -> float:
        """Estimated seconds until ``tokens`` could be acquired for ``key``."""
        config = self.config_for(key)
        requested = _check_tokens(tokens, "tokens")
        if requested > config.capacity:
            raise ValueError(
                f"tokens ({requested}) exceeds the burst capacity ({config.capacity})"
            )
        state = self._current(key, now)
        return wait_time_seconds(state.tokens, requested, config.refill_rate)

    def consume(self, key: str, now: float, tokens: int = 1) -> AcquireResult:
        """Try to take ``tokens`` for ``key`` at ``now``.

        The bucket is always refilled to ``now``.  A refused request takes
        nothing and reports the wait until it would succeed.
        """
        config = self.config_for(key)
        requested = _check_tokens(tokens, "tokens")
        if requested > config.capacity:
            raise ValueError(
                f"tokens ({requested}) exceeds the burst capacity ({config.capacity})"
            )
        state = self._current(key, now)
        if state.tokens >= requested:
            level = state.tokens - requested
            self._states[key] = BucketState(tokens=level, updated_at=state.updated_at)
            return AcquireResult(key=key, allowed=True, remaining=level, retry_after=0.0)
        wait = wait_time_seconds(state.tokens, requested, config.refill_rate)
        return AcquireResult(
            key=key, allowed=False, remaining=state.tokens, retry_after=wait
        )

    def consume_batch(
        self, requests: Iterable[AcquireRequest]
    ) -> tuple[AcquireResult, ...]:
        """Apply ``requests`` in the order given; results match that order.

        If any request fails, no bucket is changed.
        """
        if isinstance(requests, (str, bytes, Mapping)) or not isinstance(
            requests, Iterable
        ):
            raise TypeError("requests must be an iterable of AcquireRequest")
        items = tuple(requests)
        for item in items:
            if not isinstance(item, AcquireRequest):
                raise TypeError(
                    f"every request must be an AcquireRequest, got {type(item).__name__}"
                )
        for item in items:
            config = self.config_for(item.key)
            if item.tokens > config.capacity:
                raise ValueError(
                    f"tokens ({item.tokens}) exceeds the burst capacity "
                    f"({config.capacity}) for key {item.key!r}"
                )
        saved = dict(self._states)
        try:
            return tuple(
                self.consume(item.key, item.now, item.tokens) for item in items
            )
        except Exception:
            self._states = saved
            raise

    def _current(self, key: str, now: float) -> BucketState:
        _check_key(key, "key")
        current = _check_time(now, "now")
        config = self.config_for(key)
        state = self._states.get(key)
        if state is None:
            state = BucketState(tokens=float(config.capacity), updated_at=current)
        else:
            state = refill(state, config, current)
        self._states[key] = state
        return state
