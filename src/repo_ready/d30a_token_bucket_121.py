"""Deterministic multi-key token bucket rate limiter (variant d30a-121).

Each key owns a bucket that holds at most ``capacity`` tokens (the burst
ceiling) and regains ``refill_rate`` tokens per second.  A request costing
``cost`` tokens is allowed when the bucket holds at least that many tokens;
otherwise it is denied and the decision reports how long the caller must
wait before the same request would succeed.

The limiter never reads a clock: every operation takes an explicit ``now``
timestamp in seconds, so results are fully reproducible.  Time may not move
backwards for a key.  Buckets start full the first time a key is seen.

All inputs are validated strictly: numbers must be finite ``int``/``float``
values (``bool`` is rejected), keys must match :data:`KEY_PATTERN`, and
request records must be mappings with exactly the documented fields.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

KEY_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:@/-]{0,127}")

_RECORD_FIELDS = frozenset({"key", "at", "cost"})
_REQUIRED_FIELDS = ("key", "at")


@dataclass(frozen=True)
class BucketConfig:
    """Burst ceiling (``capacity`` tokens) and refill speed (tokens/second)."""

    capacity: float
    refill_rate: float

    def __post_init__(self) -> None:
        _positive_number(self.capacity, "capacity")
        _positive_number(self.refill_rate, "refill_rate")


@dataclass(frozen=True)
class BucketState:
    """Tokens held by a bucket as of ``updated_at`` seconds."""

    tokens: float
    updated_at: float

    def __post_init__(self) -> None:
        _non_negative_number(self.tokens, "tokens")
        _non_negative_number(self.updated_at, "updated_at")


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
    """Return ``state`` advanced to ``now``, capped at the burst ceiling.

    Raises ``ValueError`` when ``now`` is earlier than ``state.updated_at``.
    """
    _non_negative_number(now, "now")
    if now < state.updated_at:
        raise ValueError("now must not be earlier than the last update")
    elapsed = now - state.updated_at
    tokens = min(config.capacity, state.tokens + elapsed * config.refill_rate)
    return BucketState(tokens=tokens, updated_at=now)


def wait_time(tokens: float, cost: float, config: BucketConfig) -> float:
    """Return seconds until a bucket holding ``tokens`` can pay ``cost``.

    Returns ``0.0`` when the tokens already suffice.  Raises ``ValueError``
    when ``cost`` exceeds the burst ceiling, since it could never be paid.
    """
    _non_negative_number(tokens, "tokens")
    _validate_cost(cost, config)
    if tokens > config.capacity:
        raise ValueError("tokens must not exceed capacity")
    if tokens >= cost:
        return 0.0
    return (cost - tokens) / config.refill_rate


class TokenBucketLimiter:
    """Token buckets keyed by name, sharing a default :class:`BucketConfig`.

    ``overrides`` maps specific keys to their own configuration.
    """

    def __init__(
        self,
        config: BucketConfig,
        overrides: Mapping[str, BucketConfig] | None = None,
    ) -> None:
        if not isinstance(config, BucketConfig):
            raise TypeError("config must be a BucketConfig")
        if overrides is None:
            overrides = {}
        if not isinstance(overrides, Mapping):
            raise TypeError("overrides must be a mapping")
        for key, override in overrides.items():
            _validate_key(key)
            if not isinstance(override, BucketConfig):
                raise TypeError("override values must be BucketConfig instances")
        self._config = config
        self._overrides = dict(overrides)
        self._states: dict[str, BucketState] = {}

    def config_for(self, key: str) -> BucketConfig:
        """Return the configuration that applies to ``key``."""
        _validate_key(key)
        return self._overrides.get(key, self._config)

    def available(self, key: str, now: float) -> float:
        """Return the tokens ``key`` holds at ``now`` without consuming any."""
        return self._advance(key, now).tokens

    def estimate_wait(self, key: str, now: float, cost: float = 1) -> float:
        """Return seconds from ``now`` until ``key`` can pay ``cost``."""
        state = self._advance(key, now)
        return wait_time(state.tokens, cost, self.config_for(key))

    def acquire(self, key: str, now: float, cost: float = 1) -> Decision:
        """Try to take ``cost`` tokens from ``key`` at ``now``."""
        config = self.config_for(key)
        _validate_cost(cost, config)
        state = self._advance(key, now)
        allowed = state.tokens >= cost
        if allowed:
            state = BucketState(tokens=state.tokens - cost, updated_at=now)
            self._states[key] = state
            wait = 0.0
        else:
            wait = wait_time(state.tokens, cost, config)
        return Decision(
            key=key,
            at=now,
            cost=cost,
            allowed=allowed,
            tokens_remaining=state.tokens,
            wait_seconds=wait,
        )

    def snapshot(self) -> tuple[tuple[str, BucketState], ...]:
        """Return every tracked bucket's state, sorted by key."""
        return tuple(sorted(self._states.items()))

    def _advance(self, key: str, now: float) -> BucketState:
        config = self.config_for(key)
        _non_negative_number(now, "now")
        state = self._states.get(key)
        if state is None:
            state = BucketState(tokens=config.capacity, updated_at=now)
        else:
            state = refill(state, config, now)
        self._states[key] = state
        return state


def process_requests(
    records: Iterable[Mapping[str, object]],
    config: BucketConfig,
    overrides: Mapping[str, BucketConfig] | None = None,
) -> tuple[Decision, ...]:
    """Run request records through a fresh limiter in chronological order.

    Each record is a mapping with ``key`` (str), ``at`` (seconds) and an
    optional ``cost`` (default ``1``).  Records are processed sorted by
    ``at``; records with equal timestamps keep their input order.  All
    records are validated before any is processed, and errors name the
    offending record index.  An empty input yields an empty tuple.
    """
    if isinstance(records, (str, bytes, Mapping)):
        raise TypeError("records must be an iterable of mappings")
    limiter = TokenBucketLimiter(config, overrides)
    parsed = [_parse_record(index, record, limiter) for index, record in enumerate(records)]
    parsed.sort(key=lambda item: item[1])
    return tuple(limiter.acquire(key, at, cost) for key, at, cost in parsed)


def _parse_record(
    index: int, record: object, limiter: TokenBucketLimiter
) -> tuple[str, float, float]:
    if not isinstance(record, Mapping):
        raise TypeError(f"record {index} must be a mapping")
    unknown = set(record) - _RECORD_FIELDS
    if unknown:
        raise ValueError(f"record {index} has unknown fields: {sorted(map(str, unknown))}")
    for field in _REQUIRED_FIELDS:
        if field not in record:
            raise ValueError(f"record {index} is missing field {field!r}")
    key, at, cost = record["key"], record["at"], record.get("cost", 1)
    try:
        config = limiter.config_for(key)  # type: ignore[arg-type]
        _non_negative_number(at, "at")
        _validate_cost(cost, config)
    except (TypeError, ValueError) as exc:
        raise type(exc)(f"record {index}: {exc}") from None
    return key, at, cost  # type: ignore[return-value]


def _validate_key(key: object) -> None:
    if not isinstance(key, str):
        raise TypeError("key must be a string")
    if not KEY_PATTERN.fullmatch(key):
        raise ValueError("key must be 1-128 characters of [A-Za-z0-9_.:@/-] starting alphanumeric")


def _validate_cost(cost: object, config: BucketConfig) -> None:
    _positive_number(cost, "cost")
    if cost > config.capacity:  # type: ignore[operator]
        raise ValueError("cost must not exceed the bucket capacity")


def _number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite:
        raise ValueError(f"{name} must be finite")
    return value


def _positive_number(value: object, name: str) -> None:
    if _number(value, name) <= 0:
        raise ValueError(f"{name} must be positive")


def _non_negative_number(value: object, name: str) -> None:
    if _number(value, name) < 0:
        raise ValueError(f"{name} must not be negative")
