"""Deterministic multi-key token bucket rate limiter (variant d28f-161).

Every bucket holds at most ``capacity`` tokens (the burst ceiling) and gains
``refill_rate`` tokens per second of elapsed time.  Time is always supplied by
the caller, so results depend only on the inputs and never on a wall clock.

``TokenBucketLimiter`` tracks one bucket per string key; a bucket is created
full the first time its key is seen.  ``evaluate_requests`` replays a batch of
request records through a fresh limiter in a stable ``(at, input index)``
order, rejecting malformed records with ``ValueError``.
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

_RECORD_FIELDS = frozenset({"key", "at", "cost"})


def _require_number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def _require_key(key: object) -> str:
    if not isinstance(key, str):
        raise TypeError(f"key must be a string, got {type(key).__name__}")
    if not key:
        raise ValueError("key must be a non-empty string")
    return key


@dataclass(frozen=True)
class BucketConfig:
    """Burst ceiling (``capacity``) and tokens gained per second."""

    capacity: float
    refill_rate: float

    def __post_init__(self) -> None:
        capacity = _require_number("capacity", self.capacity)
        refill_rate = _require_number("refill_rate", self.refill_rate)
        if capacity <= 0:
            raise ValueError(f"capacity must be positive, got {self.capacity!r}")
        if refill_rate < 0:
            raise ValueError(
                f"refill_rate must be non-negative, got {self.refill_rate!r}"
            )
        object.__setattr__(self, "capacity", capacity)
        object.__setattr__(self, "refill_rate", refill_rate)


@dataclass(frozen=True)
class BucketState:
    """Token count of a bucket as of time ``updated_at``."""

    tokens: float
    updated_at: float

    def __post_init__(self) -> None:
        tokens = _require_number("tokens", self.tokens)
        updated_at = _require_number("updated_at", self.updated_at)
        if tokens < 0:
            raise ValueError(f"tokens must be non-negative, got {self.tokens!r}")
        object.__setattr__(self, "tokens", tokens)
        object.__setattr__(self, "updated_at", updated_at)


@dataclass(frozen=True)
class Decision:
    """Outcome of one acquire attempt against a key's bucket."""

    key: str
    at: float
    cost: float
    allowed: bool
    tokens_remaining: float
    wait_seconds: float


def _check_cost(cost: object, config: BucketConfig) -> float:
    value = _require_number("cost", cost)
    if value <= 0:
        raise ValueError(f"cost must be positive, got {cost!r}")
    if value > config.capacity:
        raise ValueError(
            f"cost {value!r} exceeds bucket capacity {config.capacity!r}"
        )
    return value


def refill(state: BucketState, config: BucketConfig, now: float) -> BucketState:
    """Return ``state`` advanced to ``now``, capped at the burst ceiling."""
    current = _require_number("now", now)
    if current < state.updated_at:
        raise ValueError(
            f"now {current!r} is earlier than last update {state.updated_at!r}"
        )
    elapsed = current - state.updated_at
    tokens = min(config.capacity, state.tokens + elapsed * config.refill_rate)
    return BucketState(tokens=tokens, updated_at=current)


def wait_time(
    state: BucketState, config: BucketConfig, now: float, cost: float = 1.0
) -> float:
    """Seconds from ``now`` until ``cost`` tokens are available.

    Returns ``0.0`` when the tokens are already available and ``math.inf`` when
    the bucket never refills.
    """
    needed = _check_cost(cost, config)
    current = refill(state, config, now)
    deficit = needed - current.tokens
    if deficit <= 0:
        return 0.0
    if config.refill_rate == 0:
        return math.inf
    return deficit / config.refill_rate


class TokenBucketLimiter:
    """Independent token buckets keyed by string, sharing one default config."""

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
            checked[_require_key(key)] = override
        self._default = config
        self._overrides = checked
        self._states: dict[str, BucketState] = {}

    def config_for(self, key: str) -> BucketConfig:
        """Return the bucket configuration that applies to ``key``."""
        return self._overrides.get(_require_key(key), self._default)

    def _state_at(self, key: str, now: float) -> BucketState:
        config = self.config_for(key)
        state = self._states.get(key)
        if state is None:
            return BucketState(tokens=config.capacity, updated_at=now)
        return refill(state, config, now)

    def peek(self, key: str, now: float) -> float:
        """Return the tokens ``key`` would hold at ``now`` without mutating."""
        current = _require_number("now", now)
        return self._state_at(_require_key(key), current).tokens

    def wait_time(self, key: str, now: float, cost: float = 1.0) -> float:
        """Seconds from ``now`` until ``key`` can spend ``cost`` tokens."""
        current = _require_number("now", now)
        key = _require_key(key)
        state = self._state_at(key, current)
        return wait_time(state, self.config_for(key), current, cost)

    def acquire(self, key: str, now: float, cost: float = 1.0) -> Decision:
        """Try to spend ``cost`` tokens from ``key``'s bucket at ``now``.

        A denied attempt still advances the bucket's clock but spends nothing.
        """
        current = _require_number("now", now)
        key = _require_key(key)
        config = self.config_for(key)
        needed = _check_cost(cost, config)
        state = self._state_at(key, current)
        wait = wait_time(state, config, current, needed)
        allowed = wait == 0.0
        if allowed:
            state = BucketState(
                tokens=max(0.0, state.tokens - needed), updated_at=current
            )
        self._states[key] = state
        return Decision(
            key=key,
            at=current,
            cost=needed,
            allowed=allowed,
            tokens_remaining=state.tokens,
            wait_seconds=wait,
        )

    def snapshot(self) -> tuple[tuple[str, BucketState], ...]:
        """Return the stored bucket states sorted by key."""
        return tuple(sorted(self._states.items()))


def _parse_record(index: int, record: object) -> tuple[str, float, float]:
    if not isinstance(record, Mapping):
        raise TypeError(f"record {index} must be a mapping")
    unknown = set(record) - _RECORD_FIELDS
    if unknown:
        names = ", ".join(sorted(map(str, unknown)))
        raise ValueError(f"record {index} has unknown fields: {names}")
    for field in ("key", "at"):
        if field not in record:
            raise ValueError(f"record {index} is missing {field!r}")
    try:
        key = _require_key(record["key"])
        at = _require_number("at", record["at"])
        cost = _require_number("cost", record.get("cost", 1.0))
    except (TypeError, ValueError) as exc:
        raise type(exc)(f"record {index}: {exc}") from None
    return key, at, cost


def evaluate_requests(
    records: Iterable[Mapping[str, object]],
    config: BucketConfig,
    overrides: Mapping[str, BucketConfig] | None = None,
) -> list[Decision]:
    """Replay request records through a fresh limiter.

    Each record needs ``key`` and ``at`` and may set ``cost`` (default 1).
    Records are processed ordered by ``at``, ties keeping input order, and the
    decisions are returned in that processing order.
    """
    parsed = [_parse_record(index, record) for index, record in enumerate(records)]
    ordered = sorted(enumerate(parsed), key=lambda item: (item[1][1], item[0]))
    limiter = TokenBucketLimiter(config, overrides)
    return [limiter.acquire(key, at, cost) for _, (key, at, cost) in ordered]
