"""Deterministic multi-key token bucket rate limiter (variant d30b-231).

Time is never read from a clock: every operation takes an explicit ``now``
timestamp in seconds, so results are fully reproducible.  Each key owns an
independent bucket that refills linearly at ``refill_rate`` tokens per second
and never holds more than ``capacity`` tokens (the burst ceiling).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "BucketConfig",
    "BucketState",
    "TokenBucketLimiter",
    "refill",
    "wait_time",
]

_RECORD_FIELDS = frozenset({"key", "tokens", "updated_at"})


def _require_number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError:
        raise ValueError(f"{name} is too large, got {value!r}") from None
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def _require_positive(name: str, value: object) -> float:
    number = _require_number(name, value)
    if number <= 0:
        raise ValueError(f"{name} must be > 0, got {value!r}")
    return number


def _require_non_negative(name: str, value: object) -> float:
    number = _require_number(name, value)
    if number < 0:
        raise ValueError(f"{name} must be >= 0, got {value!r}")
    return number


def _require_key(key: object) -> str:
    if not isinstance(key, str):
        raise TypeError(f"key must be a str, got {type(key).__name__}")
    if not key or key != key.strip():
        raise ValueError(f"key must be non-empty without surrounding whitespace, got {key!r}")
    return key


@dataclass(frozen=True)
class BucketConfig:
    """Burst ceiling (``capacity``) and refill speed in tokens per second."""

    capacity: float
    refill_rate: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "capacity", _require_positive("capacity", self.capacity))
        object.__setattr__(
            self, "refill_rate", _require_positive("refill_rate", self.refill_rate)
        )


@dataclass(frozen=True)
class BucketState:
    """Token count of one bucket as of timestamp ``updated_at``."""

    tokens: float
    updated_at: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "tokens", _require_non_negative("tokens", self.tokens))
        object.__setattr__(
            self, "updated_at", _require_non_negative("updated_at", self.updated_at)
        )


def refill(state: BucketState, config: BucketConfig, now: float) -> BucketState:
    """Return ``state`` advanced to ``now``, capped at the burst ceiling.

    Raises ``ValueError`` if ``now`` precedes ``state.updated_at`` or the
    state already holds more tokens than ``config.capacity``.
    """
    now = _require_non_negative("now", now)
    if now < state.updated_at:
        raise ValueError(f"now ({now!r}) precedes last update ({state.updated_at!r})")
    if state.tokens > config.capacity:
        raise ValueError(
            f"tokens ({state.tokens!r}) exceed capacity ({config.capacity!r})"
        )
    elapsed = now - state.updated_at
    tokens = min(config.capacity, state.tokens + elapsed * config.refill_rate)
    return BucketState(tokens=tokens, updated_at=now)


def wait_time(
    state: BucketState, config: BucketConfig, now: float, cost: float = 1
) -> float:
    """Seconds from ``now`` until ``cost`` tokens are available (0.0 if already).

    Raises ``ValueError`` if ``cost`` exceeds the burst ceiling, since such a
    request could never be satisfied.
    """
    cost = _require_positive("cost", cost)
    if cost > config.capacity:
        raise ValueError(f"cost ({cost!r}) exceeds capacity ({config.capacity!r})")
    current = refill(state, config, now)
    deficit = cost - current.tokens
    return max(0.0, deficit / config.refill_rate)


class TokenBucketLimiter:
    """Independent token buckets per key sharing one :class:`BucketConfig`.

    Unseen keys start full at the timestamp of their first use.
    """

    def __init__(self, config: BucketConfig) -> None:
        if not isinstance(config, BucketConfig):
            raise TypeError(f"config must be a BucketConfig, got {type(config).__name__}")
        self._config = config
        self._states: dict[str, BucketState] = {}

    @property
    def config(self) -> BucketConfig:
        return self._config

    @classmethod
    def from_records(
        cls, config: BucketConfig, records: Iterable[Mapping[str, object]]
    ) -> TokenBucketLimiter:
        """Build a limiter from ``{"key", "tokens", "updated_at"}`` records.

        Malformed records (wrong type, missing or extra fields, invalid
        values, tokens above capacity, duplicate keys) raise an error.
        """
        limiter = cls(config)
        for index, record in enumerate(records):
            if not isinstance(record, Mapping):
                raise TypeError(f"record {index} must be a mapping, got {type(record).__name__}")
            fields = set(record)
            if fields != _RECORD_FIELDS:
                missing = sorted(_RECORD_FIELDS - fields, key=str)
                extra = sorted(fields - _RECORD_FIELDS, key=str)
                raise ValueError(f"record {index} has missing {missing} / extra {extra} fields")
            key = _require_key(record["key"])
            if key in limiter._states:
                raise ValueError(f"record {index} duplicates key {key!r}")
            state = BucketState(tokens=record["tokens"], updated_at=record["updated_at"])
            if state.tokens > config.capacity:
                raise ValueError(
                    f"record {index} tokens ({state.tokens!r}) exceed capacity "
                    f"({config.capacity!r})"
                )
            limiter._states[key] = state
        return limiter

    def _current(self, key: str, now: float) -> BucketState:
        key = _require_key(key)
        state = self._states.get(key)
        if state is None:
            now = _require_non_negative("now", now)
            return BucketState(tokens=self._config.capacity, updated_at=now)
        return refill(state, self._config, now)

    def available(self, key: str, now: float) -> float:
        """Tokens ``key`` could spend at ``now`` (does not mutate state)."""
        return self._current(key, now).tokens

    def wait_time(self, key: str, now: float, cost: float = 1) -> float:
        """Seconds until ``key`` can spend ``cost`` tokens (does not mutate state)."""
        return wait_time(self._current(key, now), self._config, now, cost)

    def try_acquire(self, key: str, now: float, cost: float = 1) -> bool:
        """Spend ``cost`` tokens for ``key`` at ``now`` if available.

        The bucket is advanced to ``now`` either way, so later calls must not
        go back in time.
        """
        cost = _require_positive("cost", cost)
        if cost > self._config.capacity:
            raise ValueError(f"cost ({cost!r}) exceeds capacity ({self._config.capacity!r})")
        current = self._current(key, now)
        allowed = current.tokens >= cost
        tokens = current.tokens - cost if allowed else current.tokens
        self._states[key] = BucketState(tokens=tokens, updated_at=current.updated_at)
        return allowed

    def keys(self) -> list[str]:
        """Tracked keys in sorted order."""
        return sorted(self._states)

    def snapshot(self, now: float) -> list[tuple[str, float]]:
        """``(key, available tokens)`` pairs at ``now``, sorted by key."""
        return [(key, self.available(key, now)) for key in self.keys()]
