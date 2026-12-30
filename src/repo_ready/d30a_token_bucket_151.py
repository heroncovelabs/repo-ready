"""Deterministic multi-key token bucket rate limiter (variant d30a-151).

Pure standard library.  Every bucket is described by a :class:`BucketConfig`:

- ``capacity``: the burst ceiling, the most tokens a bucket can hold;
- ``refill_rate``: tokens added per second, up to the ceiling.

A new bucket starts full.  Time is never read from a clock: every call takes
an explicit ``now`` (seconds, any epoch), so results are reproducible.  Time
may not move backwards for a key.

:class:`TokenBucketLimiter` keeps one bucket per key, using per-key overrides
where given and a default config otherwise.  :func:`parse_bucket_configs`
turns raw records (``{"key": ..., "capacity": ..., "refill_rate": ...}``) into
validated overrides, rejecting malformed records and duplicate keys.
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
    "estimate_wait",
    "parse_bucket_configs",
    "refill",
]

_RECORD_FIELDS = frozenset({"key", "capacity", "refill_rate"})


def _number(value: object, field: str) -> float:
    """Return ``value`` as a finite float, rejecting bools and non-numbers."""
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


def _key(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"key must be a non-empty string, got {value!r}")
    if value != value.strip():
        raise ValueError(f"key must not have surrounding whitespace, got {value!r}")
    return value


@dataclass(frozen=True)
class BucketConfig:
    """Burst ceiling (tokens) and refill rate (tokens per second)."""

    capacity: float
    refill_rate: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "capacity", _positive(self.capacity, "capacity"))
        object.__setattr__(self, "refill_rate", _positive(self.refill_rate, "refill_rate"))


@dataclass(frozen=True)
class BucketState:
    """Tokens held by a bucket as of ``updated_at``."""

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
    """Outcome of an acquire attempt; ``wait_seconds`` is 0 when allowed."""

    key: str
    allowed: bool
    tokens_remaining: float
    wait_seconds: float


def _cost(value: object, config: BucketConfig) -> float:
    cost = _positive(value, "cost")
    if cost > config.capacity:
        raise ValueError(f"cost {value!r} exceeds burst capacity {config.capacity!r}")
    return cost


def refill(state: BucketState, config: BucketConfig, now: float) -> BucketState:
    """Return ``state`` advanced to ``now``, capped at the burst ceiling."""
    now = _number(now, "now")
    if now < state.updated_at:
        raise ValueError(f"now {now!r} is before last update {state.updated_at!r}")
    elapsed = now - state.updated_at
    tokens = min(config.capacity, state.tokens + elapsed * config.refill_rate)
    return BucketState(tokens=tokens, updated_at=now)


def estimate_wait(tokens: float, cost: float, config: BucketConfig) -> float:
    """Seconds until a bucket holding ``tokens`` can pay ``cost``."""
    tokens = _number(tokens, "tokens")
    if not 0 <= tokens <= config.capacity:
        raise ValueError(f"tokens must be within [0, {config.capacity!r}], got {tokens!r}")
    cost = _cost(cost, config)
    deficit = cost - tokens
    return deficit / config.refill_rate if deficit > 0 else 0.0


def parse_bucket_configs(records: Iterable[Mapping[str, object]]) -> dict[str, BucketConfig]:
    """Validate override records into a key-sorted ``{key: BucketConfig}``."""
    configs: dict[str, BucketConfig] = {}
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise ValueError(f"record {index} must be a mapping, got {record!r}")
        missing = _RECORD_FIELDS - record.keys()
        unknown = record.keys() - _RECORD_FIELDS
        if missing or unknown:
            raise ValueError(
                f"record {index} must have exactly the fields {sorted(_RECORD_FIELDS)}, "
                f"missing {sorted(missing, key=str)}, unknown {sorted(unknown, key=str)}"
            )
        key = _key(record["key"])
        if key in configs:
            raise ValueError(f"record {index} duplicates key {key!r}")
        configs[key] = BucketConfig(capacity=record["capacity"], refill_rate=record["refill_rate"])  # type: ignore[arg-type]
    return dict(sorted(configs.items()))


class TokenBucketLimiter:
    """One token bucket per key, created full on first use."""

    def __init__(
        self,
        default: BucketConfig,
        overrides: Mapping[str, BucketConfig] | None = None,
    ) -> None:
        if not isinstance(default, BucketConfig):
            raise TypeError(f"default must be a BucketConfig, got {default!r}")
        checked: dict[str, BucketConfig] = {}
        for key, config in (overrides or {}).items():
            if not isinstance(config, BucketConfig):
                raise TypeError(f"override for {key!r} must be a BucketConfig, got {config!r}")
            checked[_key(key)] = config
        self._default = default
        self._overrides = checked
        self._states: dict[str, BucketState] = {}

    def config_for(self, key: str) -> BucketConfig:
        """Return the config governing ``key``."""
        return self._overrides.get(_key(key), self._default)

    def peek(self, key: str, now: float) -> BucketState:
        """Return the bucket for ``key`` advanced to ``now`` without spending."""
        config = self.config_for(key)
        state = self._states.get(key)
        if state is None:
            return BucketState(tokens=config.capacity, updated_at=_number(now, "now"))
        return refill(state, config, now)

    def wait_time(self, key: str, now: float, cost: float = 1) -> float:
        """Seconds from ``now`` until ``key`` can pay ``cost``."""
        state = self.peek(key, now)
        return estimate_wait(state.tokens, cost, self.config_for(key))

    def acquire(self, key: str, now: float, cost: float = 1) -> Decision:
        """Spend ``cost`` tokens from ``key`` if available at ``now``."""
        config = self.config_for(key)
        cost = _cost(cost, config)
        state = self.peek(key, now)
        if state.tokens >= cost:
            state = BucketState(tokens=state.tokens - cost, updated_at=state.updated_at)
            self._states[key] = state
            return Decision(key=key, allowed=True, tokens_remaining=state.tokens, wait_seconds=0.0)
        self._states[key] = state
        wait = estimate_wait(state.tokens, cost, config)
        return Decision(key=key, allowed=False, tokens_remaining=state.tokens, wait_seconds=wait)

    def snapshot(self) -> list[tuple[str, BucketState]]:
        """Return every tracked bucket as ``(key, state)`` pairs sorted by key."""
        return sorted(self._states.items())
