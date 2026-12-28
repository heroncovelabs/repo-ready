"""Deterministic multi-key token bucket rate limiter (variant d28f-131).

Pure standard library.  Every bucket is described by a :class:`BucketConfig`:

- ``capacity``: the burst ceiling, the most tokens a bucket can hold;
- ``refill_rate``: tokens added per second, accrued continuously.

Time is always injected as a ``now`` value in seconds, so results never depend
on the wall clock.  A new key starts with a full bucket at its first
observation; afterwards ``now`` may not move backwards for that key.

:class:`TokenBucketLimiter` tracks one bucket per key, with optional per-key
configuration overrides.  :func:`evaluate_requests` replays a batch of request
records (mappings with ``key``, ``at`` and optional ``cost``) in order of
``at``, ties broken by input position, and returns one :class:`Decision` each.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "BucketConfig",
    "BucketState",
    "Decision",
    "TokenBucketLimiter",
    "evaluate_requests",
    "refill",
    "wait_time",
]

#: Tolerance absorbing float rounding when comparing token counts.
_EPSILON = 1e-9


def _check_number(name: str, value: object, *, positive: bool = False) -> float:
    """Return ``value`` as a float, rejecting bools, non-finite and negatives."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if positive and number <= 0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    if number < 0:
        raise ValueError(f"{name} must not be negative, got {value!r}")
    return number


def _check_key(key: object) -> str:
    if not isinstance(key, str):
        raise TypeError(f"key must be a string, got {type(key).__name__}")
    if not key.strip():
        raise ValueError("key must be a non-empty string")
    return key


@dataclass(frozen=True)
class BucketConfig:
    """Burst ceiling (tokens) and refill rate (tokens per second)."""

    capacity: float
    refill_rate: float

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "capacity", _check_number("capacity", self.capacity, positive=True)
        )
        object.__setattr__(
            self,
            "refill_rate",
            _check_number("refill_rate", self.refill_rate, positive=True),
        )


@dataclass(frozen=True)
class BucketState:
    """Tokens held by a bucket as of ``updated_at`` seconds."""

    tokens: float
    updated_at: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "tokens", _check_number("tokens", self.tokens))
        object.__setattr__(
            self, "updated_at", _check_number("updated_at", self.updated_at)
        )


@dataclass(frozen=True)
class Decision:
    """Outcome of one acquire attempt.

    ``tokens_remaining`` is the bucket level after the attempt and
    ``wait_seconds`` is how long a denied request must wait (``0.0`` when
    allowed).
    """

    key: str
    at: float
    cost: float
    allowed: bool
    tokens_remaining: float
    wait_seconds: float


def refill(state: BucketState, config: BucketConfig, now: float) -> BucketState:
    """Return ``state`` advanced to ``now``, capped at the burst ceiling."""
    now = _check_number("now", now)
    if now < state.updated_at:
        raise ValueError(
            f"now ({now!r}) is earlier than the last update ({state.updated_at!r})"
        )
    elapsed = now - state.updated_at
    tokens = min(config.capacity, state.tokens + elapsed * config.refill_rate)
    return BucketState(tokens=tokens, updated_at=now)


def wait_time(
    state: BucketState, config: BucketConfig, now: float, cost: float = 1
) -> float:
    """Seconds from ``now`` until ``cost`` tokens are available (``0.0`` if now).

    A ``cost`` above the burst ceiling can never be served and raises
    :class:`ValueError`.
    """
    cost = _check_number("cost", cost, positive=True)
    if cost > config.capacity:
        raise ValueError(
            f"cost {cost!r} exceeds bucket capacity {config.capacity!r}"
        )
    current = refill(state, config, now)
    deficit = cost - current.tokens
    if deficit <= _EPSILON:
        return 0.0
    return deficit / config.refill_rate


class TokenBucketLimiter:
    """Independent token buckets keyed by string, driven by injected time."""

    def __init__(
        self,
        default: BucketConfig,
        overrides: Mapping[str, BucketConfig] | None = None,
    ) -> None:
        if not isinstance(default, BucketConfig):
            raise TypeError("default must be a BucketConfig")
        checked: dict[str, BucketConfig] = {}
        for key, config in (overrides or {}).items():
            if not isinstance(config, BucketConfig):
                raise TypeError(f"override for {key!r} must be a BucketConfig")
            checked[_check_key(key)] = config
        self._default = default
        self._overrides = checked
        self._states: dict[str, BucketState] = {}

    def config_for(self, key: str) -> BucketConfig:
        """Return the configuration that applies to ``key``."""
        return self._overrides.get(_check_key(key), self._default)

    def _current(self, key: str, now: float) -> BucketState:
        config = self.config_for(key)
        state = self._states.get(key)
        if state is None:
            return BucketState(tokens=config.capacity, updated_at=now)
        return refill(state, config, now)

    def available(self, key: str, now: float) -> float:
        """Tokens ``key`` holds at ``now`` without consuming any."""
        now = _check_number("now", now)
        return self._current(key, now).tokens

    def wait_time(self, key: str, now: float, cost: float = 1) -> float:
        """Seconds ``key`` must wait from ``now`` before ``cost`` is allowed."""
        now = _check_number("now", now)
        return wait_time(self._current(key, now), self.config_for(key), now, cost)

    def try_acquire(self, key: str, now: float, cost: float = 1) -> Decision:
        """Consume ``cost`` tokens from ``key`` if available and report it."""
        now = _check_number("now", now)
        cost = _check_number("cost", cost, positive=True)
        config = self.config_for(key)
        state = self._current(key, now)
        wait = wait_time(state, config, now, cost)
        allowed = wait == 0.0
        tokens = max(0.0, state.tokens - cost) if allowed else state.tokens
        self._states[key] = BucketState(tokens=tokens, updated_at=now)
        return Decision(
            key=key,
            at=now,
            cost=cost,
            allowed=allowed,
            tokens_remaining=tokens,
            wait_seconds=wait,
        )

    def snapshot(self) -> list[tuple[str, BucketState]]:
        """Stored bucket states sorted by key."""
        return sorted(self._states.items())


def _parse_record(index: int, record: object) -> tuple[str, float, float]:
    if not isinstance(record, Mapping):
        raise TypeError(f"record {index} must be a mapping")
    for field in ("key", "at"):
        if field not in record:
            raise ValueError(f"record {index} is missing {field!r}")
    try:
        key = _check_key(record["key"])
        at = _check_number("at", record["at"])
        cost = _check_number("cost", record.get("cost", 1), positive=True)
    except (TypeError, ValueError) as exc:
        raise type(exc)(f"record {index}: {exc}") from None
    return key, at, cost


def evaluate_requests(
    records: Iterable[Mapping[str, object]],
    default: BucketConfig,
    overrides: Mapping[str, BucketConfig] | None = None,
) -> list[Decision]:
    """Replay request records through a fresh limiter in time order.

    All records are validated before any is evaluated.  Requests are processed
    by ``at``, ties keeping input order, and decisions are returned in that
    processing order.
    """
    limiter = TokenBucketLimiter(default, overrides)
    parsed = [_parse_record(index, record) for index, record in enumerate(records)]
    for index, (key, _, cost) in enumerate(parsed):
        capacity = limiter.config_for(key).capacity
        if cost > capacity:
            raise ValueError(
                f"record {index}: cost {cost!r} exceeds bucket capacity {capacity!r}"
            )
    ordered = sorted(enumerate(parsed), key=lambda item: (item[1][1], item[0]))
    return [limiter.try_acquire(key, at, cost) for _, (key, at, cost) in ordered]
