"""Deterministic multi-key token bucket rate limiter (variant d30a-201).

Each key owns a bucket holding at most ``capacity`` tokens (the burst
ceiling).  Tokens refill continuously at ``refill_rate`` tokens per second up
to that ceiling.  Callers pass the current time explicitly, so the limiter
never reads a clock and every result is reproducible.

A key seen for the first time starts with a full bucket.  Time for a key may
not move backwards, and a request may never cost more than the bucket can
hold, because such a request could never succeed.

Per-key limits may be loaded from plain mapping records such as
``{"key": "api", "capacity": 10, "refill_rate": 2.5}``; malformed records are
rejected with :class:`ValueError` or :class:`TypeError`.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

_KEY_RE = re.compile(r"[A-Za-z0-9_.:-]{1,128}")
_RECORD_FIELDS = frozenset({"key", "capacity", "refill_rate"})


def _require_number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    try:
        number = float(value)
    except OverflowError:
        raise ValueError(f"{name} must be finite") from None
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _require_positive(name: str, value: object) -> float:
    number = _require_number(name, value)
    if number <= 0:
        raise ValueError(f"{name} must be greater than zero")
    return number


def _require_non_negative(name: str, value: object) -> float:
    number = _require_number(name, value)
    if number < 0:
        raise ValueError(f"{name} must not be negative")
    return number


def validate_key(key: object) -> str:
    """Return ``key`` if it is 1-128 characters of ``[A-Za-z0-9_.:-]``."""
    if not isinstance(key, str):
        raise TypeError("key must be a string")
    if _KEY_RE.fullmatch(key) is None:
        raise ValueError("key must be 1-128 characters of [A-Za-z0-9_.:-]")
    return key


@dataclass(frozen=True)
class BucketConfig:
    """Burst ceiling (``capacity`` tokens) and refill rate in tokens/second."""

    capacity: float
    refill_rate: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "capacity", _require_positive("capacity", self.capacity))
        object.__setattr__(
            self, "refill_rate", _require_positive("refill_rate", self.refill_rate)
        )


@dataclass(frozen=True)
class BucketState:
    """Tokens held by a bucket as of time ``updated_at`` (seconds)."""

    tokens: float
    updated_at: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "tokens", _require_non_negative("tokens", self.tokens))
        object.__setattr__(
            self, "updated_at", _require_non_negative("updated_at", self.updated_at)
        )


@dataclass(frozen=True)
class Decision:
    """Outcome of an acquire attempt.

    ``remaining`` is the token count after the attempt and ``retry_after`` is
    the number of seconds until the request could succeed (``0.0`` if allowed).
    """

    allowed: bool
    remaining: float
    retry_after: float


def refill(state: BucketState, config: BucketConfig, now: float) -> BucketState:
    """Return ``state`` advanced to ``now``, capped at the burst ceiling."""
    now = _require_non_negative("now", now)
    if now < state.updated_at:
        raise ValueError("now must not be earlier than the last update")
    elapsed = now - state.updated_at
    tokens = min(config.capacity, state.tokens + elapsed * config.refill_rate)
    return BucketState(tokens=tokens, updated_at=now)


def wait_time(state: BucketState, config: BucketConfig, cost: float = 1) -> float:
    """Return seconds until ``state`` holds ``cost`` tokens (``0.0`` if it does)."""
    cost = _check_cost(cost, config)
    deficit = cost - state.tokens
    if deficit <= 0:
        return 0.0
    return deficit / config.refill_rate


def _check_cost(cost: object, config: BucketConfig) -> float:
    number = _require_positive("cost", cost)
    if number > config.capacity:
        raise ValueError("cost must not exceed the bucket capacity")
    return number


def parse_bucket_record(record: object) -> tuple[str, BucketConfig]:
    """Parse one ``{"key", "capacity", "refill_rate"}`` mapping."""
    if not isinstance(record, Mapping):
        raise TypeError("record must be a mapping")
    fields = set(record)
    missing = sorted(_RECORD_FIELDS - fields)
    if missing:
        raise ValueError(f"record is missing fields: {', '.join(missing)}")
    unknown = fields - _RECORD_FIELDS
    if unknown:
        names = sorted(str(name) for name in unknown)
        raise ValueError(f"record has unknown fields: {', '.join(names)}")
    key = validate_key(record["key"])
    return key, BucketConfig(record["capacity"], record["refill_rate"])


def parse_bucket_records(records: Iterable[object]) -> dict[str, BucketConfig]:
    """Parse records into a key-sorted mapping, rejecting duplicate keys."""
    configs: dict[str, BucketConfig] = {}
    for record in records:
        key, config = parse_bucket_record(record)
        if key in configs:
            raise ValueError(f"duplicate key in records: {key}")
        configs[key] = config
    return dict(sorted(configs.items()))


class TokenBucketLimiter:
    """Token buckets keyed by string, with optional per-key overrides."""

    def __init__(
        self,
        default: BucketConfig,
        overrides: Mapping[str, BucketConfig] | None = None,
    ) -> None:
        if not isinstance(default, BucketConfig):
            raise TypeError("default must be a BucketConfig")
        checked: dict[str, BucketConfig] = {}
        for key, config in (overrides or {}).items():
            validate_key(key)
            if not isinstance(config, BucketConfig):
                raise TypeError("override values must be BucketConfig")
            checked[key] = config
        self._default = default
        self._overrides = checked
        self._states: dict[str, BucketState] = {}

    def config_for(self, key: str) -> BucketConfig:
        """Return the limits that apply to ``key``."""
        return self._overrides.get(validate_key(key), self._default)

    def _advance(self, key: str, now: float) -> tuple[BucketConfig, BucketState]:
        config = self.config_for(key)
        now = _require_non_negative("now", now)
        state = self._states.get(key)
        if state is None:
            state = BucketState(tokens=config.capacity, updated_at=now)
        state = refill(state, config, now)
        self._states[key] = state
        return config, state

    def available(self, key: str, now: float) -> float:
        """Return the tokens ``key`` holds at time ``now``."""
        return self._advance(key, now)[1].tokens

    def wait_time(self, key: str, now: float, cost: float = 1) -> float:
        """Return seconds from ``now`` until ``key`` could spend ``cost`` tokens."""
        config, state = self._advance(key, now)
        return wait_time(state, config, cost)

    def try_acquire(self, key: str, now: float, cost: float = 1) -> Decision:
        """Spend ``cost`` tokens from ``key`` at ``now`` if enough are available."""
        config, state = self._advance(key, now)
        retry_after = wait_time(state, config, cost)
        if retry_after > 0:
            return Decision(allowed=False, remaining=state.tokens, retry_after=retry_after)
        remaining = state.tokens - _check_cost(cost, config)
        self._states[key] = BucketState(tokens=remaining, updated_at=state.updated_at)
        return Decision(allowed=True, remaining=remaining, retry_after=0.0)

    def snapshot(self) -> tuple[tuple[str, BucketState], ...]:
        """Return every tracked bucket's state, sorted by key."""
        return tuple(sorted(self._states.items()))
