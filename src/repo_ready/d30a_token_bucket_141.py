"""Deterministic multi-key token bucket rate limiter (variant d30a-141).

Each key owns a bucket that holds at most ``capacity`` tokens (the burst
ceiling) and refills continuously at ``refill_rate`` tokens per second.  The
limiter never reads a clock: every call takes an explicit ``now`` timestamp in
seconds, so results are fully reproducible.  Time may not move backwards for a
bucket; doing so raises ``ValueError``.

Buckets start full the first time a key is seen.  State can be exported with
:meth:`TokenBucketLimiter.export_records` and restored with
:meth:`TokenBucketLimiter.from_records`; both use records ordered by key.

Validation is strict: numbers must be finite ``int`` or ``float`` values
(``bool`` is rejected), keys must be 1-128 printable non-whitespace
characters, and
malformed records raise ``TypeError`` or ``ValueError`` naming the field.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

MAX_KEY_LENGTH = 128

_KEY_RE = re.compile(r"\S{1,%d}" % MAX_KEY_LENGTH)
_RECORD_FIELDS = frozenset({"key", "tokens", "updated_at"})


def _number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _positive(name: str, value: object) -> float:
    result = _number(name, value)
    if result <= 0:
        raise ValueError(f"{name} must be greater than zero")
    return result


def _non_negative(name: str, value: object) -> float:
    result = _number(name, value)
    if result < 0:
        raise ValueError(f"{name} must not be negative")
    return result


def validate_key(key: object) -> str:
    """Return ``key`` if it is 1-128 printable non-whitespace characters."""
    if not isinstance(key, str):
        raise TypeError("key must be a string")
    if not _KEY_RE.fullmatch(key) or not key.isprintable():
        raise ValueError(
            f"key must be 1-{MAX_KEY_LENGTH} printable characters "
            "without whitespace"
        )
    return key


@dataclass(frozen=True)
class BucketConfig:
    """Burst ceiling (``capacity``) and refill speed in tokens per second."""

    capacity: float
    refill_rate: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "capacity", _positive("capacity", self.capacity))
        object.__setattr__(
            self, "refill_rate", _positive("refill_rate", self.refill_rate)
        )


@dataclass(frozen=True)
class BucketState:
    """Token count of one bucket as of ``updated_at`` seconds."""

    tokens: float
    updated_at: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "tokens", _non_negative("tokens", self.tokens))
        object.__setattr__(self, "updated_at", _number("updated_at", self.updated_at))


@dataclass(frozen=True)
class AcquireResult:
    """Outcome of an acquire attempt.

    ``remaining`` is the token count after the attempt and ``retry_after`` the
    seconds to wait before the same request would succeed (``0.0`` if allowed).
    """

    allowed: bool
    remaining: float
    retry_after: float


def _check_cost(config: BucketConfig, cost: object) -> float:
    value = _positive("cost", cost)
    if value > config.capacity:
        raise ValueError("cost must not exceed bucket capacity")
    return value


def refill(config: BucketConfig, state: BucketState, now: object) -> BucketState:
    """Return ``state`` advanced to ``now``, capped at ``config.capacity``."""
    at = _number("now", now)
    if at < state.updated_at:
        raise ValueError("now must not be earlier than the last update")
    elapsed = at - state.updated_at
    tokens = min(config.capacity, state.tokens + elapsed * config.refill_rate)
    return BucketState(tokens=tokens, updated_at=at)


def wait_time(
    config: BucketConfig, state: BucketState, now: object, cost: object = 1
) -> float:
    """Return seconds from ``now`` until ``cost`` tokens are available."""
    needed = _check_cost(config, cost)
    current = refill(config, state, now)
    deficit = needed - current.tokens
    if deficit <= 0:
        return 0.0
    return deficit / config.refill_rate


def try_acquire(
    config: BucketConfig, state: BucketState, now: object, cost: object = 1
) -> tuple[AcquireResult, BucketState]:
    """Try to take ``cost`` tokens at ``now``; return the result and new state.

    A denied attempt consumes nothing but still advances the state to ``now``.
    """
    needed = _check_cost(config, cost)
    current = refill(config, state, now)
    if current.tokens >= needed:
        updated = BucketState(current.tokens - needed, current.updated_at)
        return AcquireResult(True, updated.tokens, 0.0), updated
    retry = (needed - current.tokens) / config.refill_rate
    return AcquireResult(False, current.tokens, retry), current


class TokenBucketLimiter:
    """Independent token buckets keyed by string, sharing a default config.

    ``overrides`` assigns a different :class:`BucketConfig` to specific keys.
    """

    def __init__(
        self,
        config: BucketConfig,
        overrides: Mapping[str, BucketConfig] | None = None,
    ) -> None:
        if not isinstance(config, BucketConfig):
            raise TypeError("config must be a BucketConfig")
        if overrides is not None and not isinstance(overrides, Mapping):
            raise TypeError("overrides must be a mapping")
        checked: dict[str, BucketConfig] = {}
        for key, override in (overrides or {}).items():
            if not isinstance(override, BucketConfig):
                raise TypeError("override values must be BucketConfig")
            checked[validate_key(key)] = override
        self._config = config
        self._overrides = checked
        self._states: dict[str, BucketState] = {}

    def config_for(self, key: str) -> BucketConfig:
        """Return the config that applies to ``key``."""
        return self._overrides.get(validate_key(key), self._config)

    def _state(self, key: str, now: object) -> BucketState:
        state = self._states.get(key)
        if state is None:
            return BucketState(self.config_for(key).capacity, _number("now", now))
        return state

    def try_acquire(self, key: str, now: object, cost: object = 1) -> AcquireResult:
        """Take ``cost`` tokens from ``key``'s bucket at ``now`` if available."""
        config = self.config_for(key)
        result, state = try_acquire(config, self._state(key, now), now, cost)
        self._states[key] = state
        return result

    def wait_time(self, key: str, now: object, cost: object = 1) -> float:
        """Return seconds from ``now`` until ``key`` can take ``cost`` tokens."""
        config = self.config_for(key)
        return wait_time(config, self._state(key, now), now, cost)

    def tokens(self, key: str, now: object) -> float:
        """Return the tokens available to ``key`` at ``now``."""
        config = self.config_for(key)
        return refill(config, self._state(key, now), now).tokens

    def keys(self) -> list[str]:
        """Return the keys with tracked state, sorted."""
        return sorted(self._states)

    def export_records(self) -> list[dict[str, object]]:
        """Return tracked bucket states as records sorted by key."""
        return [
            {"key": key, "tokens": state.tokens, "updated_at": state.updated_at}
            for key, state in sorted(self._states.items())
        ]

    @classmethod
    def from_records(
        cls,
        config: BucketConfig,
        records: Iterable[Mapping[str, object]],
        overrides: Mapping[str, BucketConfig] | None = None,
    ) -> TokenBucketLimiter:
        """Build a limiter whose buckets are restored from ``records``.

        Each record must be a mapping with exactly ``key``, ``tokens`` and
        ``updated_at``.  Duplicate keys and token counts above the key's
        capacity are rejected.
        """
        limiter = cls(config, overrides)
        for index, record in enumerate(records):
            if not isinstance(record, Mapping):
                raise TypeError(f"record {index} must be a mapping")
            fields = set(record)
            if fields != _RECORD_FIELDS:
                raise ValueError(
                    f"record {index} must have exactly the fields "
                    "key, tokens, updated_at"
                )
            key = validate_key(record["key"])
            if key in limiter._states:
                raise ValueError(f"record {index} repeats a key")
            state = BucketState(record["tokens"], record["updated_at"])  # type: ignore[arg-type]
            if state.tokens > limiter.config_for(key).capacity:
                raise ValueError(f"record {index} tokens exceed capacity")
            limiter._states[key] = state
        return limiter
