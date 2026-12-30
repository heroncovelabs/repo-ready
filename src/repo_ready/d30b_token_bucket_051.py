"""Deterministic multi-key token bucket rate limiter (variant d30b-051).

Pure standard library.  Each key owns a bucket described by a
:class:`BucketConfig`:

- ``capacity``: the burst ceiling, the most tokens the bucket can hold;
- ``refill_rate``: tokens added per second, accrued continuously.

Time is never read from a clock: every call takes an explicit ``now`` in
seconds, so results depend only on the inputs.  Time must not move backwards
for a key.  A new bucket starts full at the first time it is seen.

:func:`refill` and :func:`wait_time` are the pure refill math;
:class:`TokenBucketLimiter` keeps the per-key state and
:func:`parse_bucket_configs` builds per-key configs from raw records such as
``{"key": "api", "capacity": 10, "refill_rate": 2.5}``.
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
    "parse_bucket_configs",
    "refill",
    "wait_time",
]

_RECORD_FIELDS = frozenset({"key", "capacity", "refill_rate"})


def _number(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a number, got {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{field} must be finite, got {value!r}")
    return result


def _positive(value: object, field: str) -> float:
    result = _number(value, field)
    if result <= 0:
        raise ValueError(f"{field} must be greater than 0, got {value!r}")
    return result


def _non_negative(value: object, field: str) -> float:
    result = _number(value, field)
    if result < 0:
        raise ValueError(f"{field} must not be negative, got {value!r}")
    return result


def _key(value: object) -> str:
    if not isinstance(value, str):
        raise ValueError(f"key must be a string, got {value!r}")
    if not value or value != value.strip() or not value.isprintable():
        raise ValueError(f"key must be non-empty, printable and unpadded, got {value!r}")
    return value


@dataclass(frozen=True)
class BucketConfig:
    """Burst ceiling (tokens) and refill rate (tokens per second) of a bucket."""

    capacity: float
    refill_rate: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "capacity", _positive(self.capacity, "capacity"))
        object.__setattr__(self, "refill_rate", _positive(self.refill_rate, "refill_rate"))


@dataclass(frozen=True)
class BucketState:
    """Tokens held by a bucket as of ``updated_at`` seconds."""

    tokens: float
    updated_at: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "tokens", _non_negative(self.tokens, "tokens"))
        object.__setattr__(self, "updated_at", _number(self.updated_at, "updated_at"))


@dataclass(frozen=True)
class Decision:
    """Outcome of an acquire attempt; ``retry_after`` is 0 when allowed."""

    key: str
    allowed: bool
    remaining: float
    retry_after: float


def _check_cost(cost: object, config: BucketConfig) -> float:
    result = _positive(cost, "cost")
    if result > config.capacity:
        raise ValueError(f"cost {result!r} exceeds burst capacity {config.capacity!r}")
    return result


def refill(state: BucketState, config: BucketConfig, now: float) -> BucketState:
    """Return ``state`` advanced to ``now``, capped at the burst ceiling."""
    now = _number(now, "now")
    if now < state.updated_at:
        raise ValueError(f"now {now!r} is earlier than last update {state.updated_at!r}")
    tokens = min(config.capacity, state.tokens + (now - state.updated_at) * config.refill_rate)
    return BucketState(tokens=tokens, updated_at=now)


def wait_time(state: BucketState, config: BucketConfig, now: float, cost: float = 1) -> float:
    """Seconds from ``now`` until ``cost`` tokens are available (0 if already)."""
    cost = _check_cost(cost, config)
    current = refill(state, config, now)
    deficit = cost - current.tokens
    return 0.0 if deficit <= 0 else deficit / config.refill_rate


def parse_bucket_configs(records: Iterable[Mapping[str, object]]) -> dict[str, BucketConfig]:
    """Build per-key configs from records, sorted by key.

    Each record needs exactly ``key``, ``capacity`` and ``refill_rate``;
    unknown or missing fields and duplicate keys are rejected.
    """
    configs: dict[str, BucketConfig] = {}
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise ValueError(f"record {index} must be a mapping, got {record!r}")
        fields = set(record)
        if fields != _RECORD_FIELDS:
            missing = sorted(_RECORD_FIELDS - fields, key=str)
            unknown = sorted(fields - _RECORD_FIELDS, key=str)
            raise ValueError(f"record {index} has missing fields {missing} and unknown fields {unknown}")
        key = _key(record["key"])
        if key in configs:
            raise ValueError(f"record {index} duplicates key {key!r}")
        try:
            configs[key] = BucketConfig(record["capacity"], record["refill_rate"])  # type: ignore[arg-type]
        except ValueError as exc:
            raise ValueError(f"record {index} ({key!r}): {exc}") from None
    return dict(sorted(configs.items()))


class TokenBucketLimiter:
    """Token buckets keyed by name, with optional per-key config overrides."""

    def __init__(self, default: BucketConfig, overrides: Mapping[str, BucketConfig] | None = None) -> None:
        if not isinstance(default, BucketConfig):
            raise ValueError(f"default must be a BucketConfig, got {default!r}")
        self._default = default
        self._overrides: dict[str, BucketConfig] = {}
        for key, config in (overrides or {}).items():
            if not isinstance(config, BucketConfig):
                raise ValueError(f"override for {key!r} must be a BucketConfig, got {config!r}")
            self._overrides[_key(key)] = config
        self._states: dict[str, BucketState] = {}

    def config_for(self, key: str) -> BucketConfig:
        """The config governing ``key``."""
        return self._overrides.get(_key(key), self._default)

    def _current(self, key: str, now: float) -> BucketState:
        config = self.config_for(key)
        state = self._states.get(key)
        if state is None:
            return BucketState(tokens=config.capacity, updated_at=_number(now, "now"))
        return refill(state, config, now)

    def available(self, key: str, now: float) -> float:
        """Tokens ``key`` would hold at ``now``; does not change state."""
        return self._current(key, now).tokens

    def wait_time(self, key: str, now: float, cost: float = 1) -> float:
        """Seconds from ``now`` until ``key`` can spend ``cost`` tokens."""
        config = self.config_for(key)
        return wait_time(self._current(key, now), config, now, cost)

    def try_acquire(self, key: str, now: float, cost: float = 1) -> Decision:
        """Spend ``cost`` tokens from ``key`` if available.

        A denied attempt still records the refill up to ``now`` but spends
        nothing; ``retry_after`` tells how long to wait.
        """
        config = self.config_for(key)
        cost = _check_cost(cost, config)
        current = self._current(key, now)
        if current.tokens >= cost:
            current = BucketState(tokens=current.tokens - cost, updated_at=current.updated_at)
            self._states[key] = current
            return Decision(key=key, allowed=True, remaining=current.tokens, retry_after=0.0)
        self._states[key] = current
        retry_after = (cost - current.tokens) / config.refill_rate
        return Decision(key=key, allowed=False, remaining=current.tokens, retry_after=retry_after)

    def snapshot(self, now: float) -> list[tuple[str, float]]:
        """``(key, tokens)`` at ``now`` for every tracked key, sorted by key."""
        return [(key, self.available(key, now)) for key in sorted(self._states)]
