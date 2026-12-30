"""Deterministic multi-key token bucket rate limiter (variant d30a-231).

Pure standard library.  Every bucket is described by a :class:`BucketConfig`:

- ``capacity``: the burst ceiling, the most tokens a bucket can hold;
- ``refill_rate``: tokens added per second, accrued continuously.

Time is never read from the system clock; callers pass ``now`` (seconds as a
finite, non-negative number), so results are fully reproducible.  A key's
bucket starts full the first time the key is seen, refills by
``elapsed * refill_rate`` up to ``capacity``, and a request of ``cost`` tokens
is allowed when the bucket holds at least ``cost`` tokens.  A refused request
consumes nothing and reports how long to wait until it would be allowed.

:func:`simulate` replays request records (mappings with ``key``, ``at`` and
an optional ``cost``) in order of ``at``, ties kept in input order, and
:meth:`TokenBucketLimiter.snapshot` lists buckets sorted by key.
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
    "refill",
    "simulate",
    "wait_seconds",
]

_RECORD_FIELDS = frozenset({"key", "at", "cost"})
_REQUIRED_FIELDS = frozenset({"key", "at"})


def _number(value: object, name: str) -> float:
    """Return ``value`` as a finite float, rejecting bools and non-numbers."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return result


def _positive(value: object, name: str) -> float:
    result = _number(value, name)
    if result <= 0:
        raise ValueError(f"{name} must be greater than 0, got {value!r}")
    return result


def _non_negative(value: object, name: str) -> float:
    result = _number(value, name)
    if result < 0:
        raise ValueError(f"{name} must not be negative, got {value!r}")
    return result


def _validate_key(key: object) -> str:
    if not isinstance(key, str):
        raise TypeError(f"key must be a string, got {type(key).__name__}")
    if not key.strip():
        raise ValueError("key must not be empty")
    if key != key.strip():
        raise ValueError(f"key must not have surrounding whitespace: {key!r}")
    return key


@dataclass(frozen=True)
class BucketConfig:
    """Burst ceiling (``capacity`` tokens) and ``refill_rate`` tokens/second."""

    capacity: float
    refill_rate: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "capacity", _positive(self.capacity, "capacity"))
        object.__setattr__(
            self, "refill_rate", _positive(self.refill_rate, "refill_rate")
        )


@dataclass(frozen=True)
class BucketState:
    """Tokens held by a bucket as of ``updated_at`` seconds."""

    tokens: float
    updated_at: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "tokens", _non_negative(self.tokens, "tokens"))
        object.__setattr__(
            self, "updated_at", _non_negative(self.updated_at, "updated_at")
        )


@dataclass(frozen=True)
class Decision:
    """Outcome of one request against a key's bucket."""

    key: str
    at: float
    cost: float
    allowed: bool
    tokens_remaining: float
    wait_seconds: float


def refill(state: BucketState, config: BucketConfig, now: float) -> BucketState:
    """Return ``state`` advanced to ``now``, capped at the burst ceiling."""
    now = _non_negative(now, "now")
    if now < state.updated_at:
        raise ValueError(
            f"now ({now!r}) must not be earlier than the last update "
            f"({state.updated_at!r})"
        )
    elapsed = now - state.updated_at
    tokens = min(config.capacity, state.tokens + elapsed * config.refill_rate)
    return BucketState(tokens=tokens, updated_at=now)


def wait_seconds(tokens: float, cost: float, config: BucketConfig) -> float:
    """Seconds until a bucket holding ``tokens`` can pay ``cost``."""
    tokens = _non_negative(tokens, "tokens")
    cost = _validate_cost(cost, config)
    if tokens >= cost:
        return 0.0
    return (cost - tokens) / config.refill_rate


def _validate_cost(cost: object, config: BucketConfig) -> float:
    result = _positive(cost, "cost")
    if result > config.capacity:
        raise ValueError(
            f"cost ({cost!r}) exceeds the burst ceiling ({config.capacity!r})"
        )
    return result


class TokenBucketLimiter:
    """Token buckets keyed by string, sharing a default :class:`BucketConfig`.

    ``overrides`` gives specific keys their own capacity and refill rate.
    """

    def __init__(
        self,
        config: BucketConfig,
        overrides: Mapping[str, BucketConfig] | None = None,
    ) -> None:
        if not isinstance(config, BucketConfig):
            raise TypeError("config must be a BucketConfig")
        checked: dict[str, BucketConfig] = {}
        for key, override in (overrides or {}).items():
            if not isinstance(override, BucketConfig):
                raise TypeError(f"override for {key!r} must be a BucketConfig")
            checked[_validate_key(key)] = override
        self._config = config
        self._overrides = checked
        self._states: dict[str, BucketState] = {}

    def config_for(self, key: str) -> BucketConfig:
        """Return the configuration that applies to ``key``."""
        return self._overrides.get(_validate_key(key), self._config)

    def _current(self, key: str, now: float) -> BucketState:
        config = self.config_for(key)
        state = self._states.get(key)
        if state is None:
            return BucketState(
                tokens=config.capacity, updated_at=_non_negative(now, "now")
            )
        return refill(state, config, now)

    def peek(self, key: str, now: float) -> float:
        """Return the tokens ``key`` holds at ``now`` without consuming any."""
        return self._current(key, now).tokens

    def wait_time(self, key: str, now: float, cost: float = 1) -> float:
        """Seconds from ``now`` until ``key`` can pay ``cost``; 0 if it can now."""
        return wait_seconds(self._current(key, now).tokens, cost, self.config_for(key))

    def acquire(self, key: str, now: float, cost: float = 1) -> Decision:
        """Try to take ``cost`` tokens from ``key`` at ``now``."""
        config = self.config_for(key)
        cost = _validate_cost(cost, config)
        state = self._current(key, now)
        wait = wait_seconds(state.tokens, cost, config)
        allowed = wait == 0.0
        tokens = state.tokens - cost if allowed else state.tokens
        self._states[key] = BucketState(tokens=tokens, updated_at=state.updated_at)
        return Decision(
            key=key,
            at=state.updated_at,
            cost=cost,
            allowed=allowed,
            tokens_remaining=tokens,
            wait_seconds=wait,
        )

    def snapshot(self) -> list[tuple[str, BucketState]]:
        """Return every seen bucket's state, sorted by key."""
        return sorted(self._states.items())


def _parse_record(
    index: int, record: object, limiter: TokenBucketLimiter
) -> tuple[str, float, float]:
    if not isinstance(record, Mapping):
        raise TypeError(f"record {index} must be a mapping")
    fields = set(record)
    missing = sorted(_REQUIRED_FIELDS - fields)
    if missing:
        raise ValueError(f"record {index} is missing {', '.join(missing)}")
    unknown = sorted(str(field) for field in fields - _RECORD_FIELDS)
    if unknown:
        raise ValueError(f"record {index} has unknown fields: {', '.join(unknown)}")
    key = _validate_key(record["key"])
    at = _non_negative(record["at"], f"record {index} at")
    cost = _validate_cost(record.get("cost", 1), limiter.config_for(key))
    return key, at, cost


def simulate(
    records: Iterable[Mapping[str, object]],
    config: BucketConfig,
    overrides: Mapping[str, BucketConfig] | None = None,
) -> list[Decision]:
    """Replay ``records`` through a fresh limiter in order of ``at``.

    All records are validated before any is applied; ties on ``at`` keep
    their input order.
    """
    limiter = TokenBucketLimiter(config, overrides)
    parsed = [
        _parse_record(index, record, limiter) for index, record in enumerate(records)
    ]
    ordered = sorted(parsed, key=lambda item: item[1])
    return [limiter.acquire(key, at, cost) for key, at, cost in ordered]
