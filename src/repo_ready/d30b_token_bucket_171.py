"""Deterministic multi-key token bucket rate limiter (variant d30b-171).

Pure standard library.  Each key owns a bucket described by a
:class:`BucketConfig`:

- ``capacity``: the burst ceiling, the most tokens a bucket can hold;
- ``refill_rate``: tokens added per second, capped at ``capacity``.

Time is never read from a clock: every call takes an explicit ``now`` in
seconds, so results are reproducible.  A bucket starts full the first time its
key is seen, and ``now`` may not move backwards for a key.

:func:`refill` and :func:`wait_seconds` are the pure refill and wait-time math;
:class:`TokenBucketLimiter` tracks one :class:`BucketState` per key.
:func:`parse_bucket_configs` validates per-key configuration records.  Every
invalid value raises :class:`ValueError`, and every listing is sorted by key.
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
    "wait_seconds",
]

_RECORD_FIELDS = frozenset({"key", "capacity", "refill_rate"})


def _number(value: object, field: str) -> float:
    """Return ``value`` as a finite float, rejecting bools and non-numbers."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a number, got {value!r}")
    try:
        result = float(value)
    except OverflowError:
        raise ValueError(f"{field} must be finite, got {value!r}") from None
    if not math.isfinite(result):
        raise ValueError(f"{field} must be finite, got {value!r}")
    return result


def _positive(value: object, field: str) -> float:
    result = _number(value, field)
    if result <= 0:
        raise ValueError(f"{field} must be greater than zero, got {value!r}")
    return result


def _key(value: object) -> str:
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ValueError(f"key must be a non-empty string without surrounding whitespace, got {value!r}")
    return value


@dataclass(frozen=True)
class BucketConfig:
    """Burst ceiling and refill rate (tokens per second) of one bucket."""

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
        tokens = _number(self.tokens, "tokens")
        if tokens < 0:
            raise ValueError(f"tokens must not be negative, got {self.tokens!r}")
        object.__setattr__(self, "tokens", tokens)
        object.__setattr__(self, "updated_at", _number(self.updated_at, "updated_at"))


@dataclass(frozen=True)
class Decision:
    """Outcome of one acquire attempt; ``wait_seconds`` is 0.0 when allowed."""

    key: str
    allowed: bool
    tokens_remaining: float
    wait_seconds: float


def refill(state: BucketState, config: BucketConfig, now: float) -> BucketState:
    """Return ``state`` advanced to ``now``, never exceeding the burst ceiling."""
    now = _number(now, "now")
    if now < state.updated_at:
        raise ValueError(f"now ({now!r}) is earlier than the last update ({state.updated_at!r})")
    elapsed = now - state.updated_at
    tokens = min(config.capacity, state.tokens + elapsed * config.refill_rate)
    return BucketState(tokens=tokens, updated_at=now)


def _cost(cost: object, config: BucketConfig) -> float:
    result = _positive(cost, "cost")
    if result > config.capacity:
        raise ValueError(f"cost {cost!r} exceeds the burst ceiling {config.capacity!r}")
    return result


def wait_seconds(state: BucketState, config: BucketConfig, cost: float = 1) -> float:
    """Seconds after ``state.updated_at`` until ``cost`` tokens are available."""
    needed = _cost(cost, config) - state.tokens
    if needed <= 0:
        return 0.0
    return needed / config.refill_rate


class TokenBucketLimiter:
    """Token buckets keyed by name, using ``default`` unless overridden."""

    def __init__(
        self,
        default: BucketConfig,
        *,
        overrides: Mapping[str, BucketConfig] | None = None,
    ) -> None:
        if not isinstance(default, BucketConfig):
            raise ValueError(f"default must be a BucketConfig, got {default!r}")
        checked: dict[str, BucketConfig] = {}
        for key, config in (overrides or {}).items():
            if not isinstance(config, BucketConfig):
                raise ValueError(f"override for {key!r} must be a BucketConfig, got {config!r}")
            checked[_key(key)] = config
        self._default = default
        self._overrides = checked
        self._states: dict[str, BucketState] = {}

    def config_for(self, key: str) -> BucketConfig:
        """Return the configuration that applies to ``key``."""
        return self._overrides.get(_key(key), self._default)

    def peek(self, key: str, now: float) -> BucketState:
        """Return the bucket for ``key`` refilled to ``now`` without storing it."""
        config = self.config_for(key)
        state = self._states.get(key)
        if state is None:
            return BucketState(tokens=config.capacity, updated_at=_number(now, "now"))
        return refill(state, config, now)

    def wait_time(self, key: str, now: float, cost: float = 1) -> float:
        """Seconds from ``now`` until ``cost`` tokens can be taken for ``key``."""
        return wait_seconds(self.peek(key, now), self.config_for(key), cost)

    def try_acquire(self, key: str, now: float, cost: float = 1) -> Decision:
        """Take ``cost`` tokens for ``key`` at ``now`` if enough are available."""
        config = self.config_for(key)
        state = self.peek(key, now)
        wait = wait_seconds(state, config, cost)
        allowed = wait == 0.0
        if allowed:
            state = BucketState(tokens=state.tokens - float(cost), updated_at=state.updated_at)
        self._states[key] = state
        return Decision(key=key, allowed=allowed, tokens_remaining=state.tokens, wait_seconds=wait)

    def snapshot(self) -> list[tuple[str, BucketState]]:
        """Return the stored bucket states sorted by key."""
        return sorted(self._states.items())


def parse_bucket_configs(records: Iterable[Mapping[str, object]]) -> dict[str, BucketConfig]:
    """Validate ``{"key", "capacity", "refill_rate"}`` records into configs sorted by key."""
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
        configs[key] = BucketConfig(capacity=record["capacity"], refill_rate=record["refill_rate"])  # type: ignore[arg-type]
    return dict(sorted(configs.items()))
