"""Deterministic multi-key token bucket rate limiter (variant d30b-081).

Every key owns a bucket that holds at most ``capacity`` tokens (the burst
ceiling) and regains ``refill_rate`` tokens per second, never exceeding the
ceiling.  Time is always supplied by the caller as a finite, non-negative
number of seconds, so results are reproducible and independent of any clock.
A bucket is created full the first time its key is seen.

``TokenBucketLimiter`` holds the per-key state, ``refill`` and
``wait_time`` expose the underlying math, and ``simulate_requests`` replays a
sequence of request records::

    {"key": "api", "at": 1.5, "cost": 2}   # "cost" is optional, default 1

Invalid arguments and malformed records raise ``ValueError`` (or
``TypeError`` for wrong types) without echoing the offending values.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

DEFAULT_COST = 1.0
_RECORD_FIELDS = frozenset({"key", "at", "cost"})


def _require_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _require_positive(value: object, name: str) -> float:
    number = _require_number(value, name)
    if number <= 0:
        raise ValueError(f"{name} must be positive")
    return number


def _require_non_negative(value: object, name: str) -> float:
    number = _require_number(value, name)
    if number < 0:
        raise ValueError(f"{name} must be non-negative")
    return number


def _require_key(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError("key must be a string")
    if not value or value.strip() != value:
        raise ValueError("key must be non-empty without surrounding whitespace")
    return value


@dataclass(frozen=True)
class BucketConfig:
    """Burst ceiling (``capacity`` tokens) and ``refill_rate`` tokens/second."""

    capacity: float
    refill_rate: float

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "capacity", _require_positive(self.capacity, "capacity")
        )
        object.__setattr__(
            self, "refill_rate", _require_positive(self.refill_rate, "refill_rate")
        )


@dataclass(frozen=True)
class BucketState:
    """Token level of one bucket as of time ``updated_at``."""

    tokens: float
    updated_at: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "tokens", _require_non_negative(self.tokens, "tokens"))
        object.__setattr__(
            self, "updated_at", _require_non_negative(self.updated_at, "updated_at")
        )


@dataclass(frozen=True)
class Decision:
    """Outcome of one acquisition attempt.

    ``remaining`` is the token level after the attempt and ``retry_after`` is
    the number of seconds until the request could succeed (``0.0`` if allowed).
    """

    key: str
    allowed: bool
    remaining: float
    retry_after: float


def _check_state(config: BucketConfig, state: BucketState) -> None:
    if state.tokens > config.capacity:
        raise ValueError("tokens must not exceed capacity")


def _check_cost(config: BucketConfig, cost: object) -> float:
    number = _require_positive(cost, "cost")
    if number > config.capacity:
        raise ValueError("cost must not exceed capacity")
    return number


def refill(config: BucketConfig, state: BucketState, now: float) -> BucketState:
    """Return ``state`` advanced to ``now``, capped at the burst ceiling."""
    _check_state(config, state)
    now = _require_non_negative(now, "now")
    if now < state.updated_at:
        raise ValueError("now must not precede the last update")
    elapsed = now - state.updated_at
    tokens = min(config.capacity, state.tokens + elapsed * config.refill_rate)
    return BucketState(tokens=tokens, updated_at=now)


def wait_time(
    config: BucketConfig, state: BucketState, now: float, cost: float = DEFAULT_COST
) -> float:
    """Seconds from ``now`` until ``cost`` tokens are available.

    Raises ``ValueError`` when ``cost`` exceeds the burst ceiling, because such
    a request can never succeed.
    """
    cost = _check_cost(config, cost)
    current = refill(config, state, now)
    deficit = cost - current.tokens
    if deficit <= 0:
        return 0.0
    return deficit / config.refill_rate


class TokenBucketLimiter:
    """Token buckets keyed by name, sharing a default :class:`BucketConfig`.

    ``overrides`` assigns a different configuration to specific keys.
    """

    def __init__(
        self,
        config: BucketConfig,
        *,
        overrides: Mapping[str, BucketConfig] | None = None,
    ) -> None:
        if not isinstance(config, BucketConfig):
            raise TypeError("config must be a BucketConfig")
        checked: dict[str, BucketConfig] = {}
        if overrides is not None:
            if not isinstance(overrides, Mapping):
                raise TypeError("overrides must be a mapping")
            for key, override in overrides.items():
                if not isinstance(override, BucketConfig):
                    raise TypeError("override values must be BucketConfig")
                checked[_require_key(key)] = override
        self._config = config
        self._overrides = checked
        self._states: dict[str, BucketState] = {}

    def config_for(self, key: str) -> BucketConfig:
        """Return the configuration that applies to ``key``."""
        return self._overrides.get(_require_key(key), self._config)

    def _current(self, key: str, now: float) -> BucketState:
        config = self.config_for(key)
        now = _require_non_negative(now, "now")
        state = self._states.get(key)
        if state is None:
            state = BucketState(tokens=config.capacity, updated_at=now)
        state = refill(config, state, now)
        self._states[key] = state
        return state

    def tokens(self, key: str, *, now: float) -> float:
        """Return the token level of ``key`` at ``now``."""
        return self._current(key, now).tokens

    def wait_time(self, key: str, *, now: float, cost: float = DEFAULT_COST) -> float:
        """Seconds from ``now`` until ``key`` can afford ``cost`` tokens."""
        config = self.config_for(key)
        cost = _check_cost(config, cost)
        state = self._current(key, now)
        return wait_time(config, state, now, cost)

    def try_acquire(
        self, key: str, *, now: float, cost: float = DEFAULT_COST
    ) -> Decision:
        """Spend ``cost`` tokens from ``key`` if available at ``now``."""
        config = self.config_for(key)
        cost = _check_cost(config, cost)
        state = self._current(key, now)
        retry_after = wait_time(config, state, now, cost)
        if retry_after > 0:
            return Decision(key, False, state.tokens, retry_after)
        remaining = state.tokens - cost
        self._states[key] = BucketState(tokens=remaining, updated_at=state.updated_at)
        return Decision(key, True, remaining, 0.0)

    def last_update(self, key: str) -> float | None:
        """Return when ``key`` was last updated, or ``None`` if never seen."""
        state = self._states.get(_require_key(key))
        return None if state is None else state.updated_at

    def keys(self) -> tuple[str, ...]:
        """Return the keys seen so far in sorted order."""
        return tuple(sorted(self._states))

    def snapshot(self, *, now: float) -> tuple[tuple[str, float], ...]:
        """Return ``(key, tokens)`` pairs at ``now``, sorted by key."""
        return tuple((key, self.tokens(key, now=now)) for key in self.keys())


def _parse_record(record: object, index: int) -> tuple[str, float, float]:
    if not isinstance(record, Mapping):
        raise ValueError(f"record {index} must be a mapping")
    fields = set(record)
    if not fields <= _RECORD_FIELDS or not {"key", "at"} <= fields:
        raise ValueError(f"record {index} must have 'key', 'at' and optional 'cost'")
    try:
        key = _require_key(record["key"])
        at = _require_non_negative(record["at"], "at")
        cost = _require_positive(record.get("cost", DEFAULT_COST), "cost")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"record {index}: {exc}") from None
    return key, at, cost


def simulate_requests(
    limiter: TokenBucketLimiter, records: Iterable[Mapping[str, Any]]
) -> tuple[Decision, ...]:
    """Replay request ``records`` against ``limiter`` in input order.

    Timestamps must be non-decreasing.  All records are validated before any
    is applied, so a malformed record leaves the limiter untouched.
    """
    if isinstance(records, (str, bytes, Mapping)):
        raise TypeError("records must be an iterable of mappings")
    parsed = [_parse_record(record, index) for index, record in enumerate(records)]
    for index in range(1, len(parsed)):
        if parsed[index][1] < parsed[index - 1][1]:
            raise ValueError(f"record {index} is earlier than the previous record")
    for index, (key, at, cost) in enumerate(parsed):
        if cost > limiter.config_for(key).capacity:
            raise ValueError(f"record {index}: cost must not exceed capacity")
        last = limiter.last_update(key)
        if last is not None and at < last:
            raise ValueError(f"record {index} is earlier than the bucket's last update")
    return tuple(
        limiter.try_acquire(key, now=at, cost=cost) for key, at, cost in parsed
    )
