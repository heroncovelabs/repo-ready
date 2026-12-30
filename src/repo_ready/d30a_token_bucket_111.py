"""Deterministic multi-key token bucket rate limiter (variant d30a-111).

Pure standard library.  Every key owns an independent bucket described by a
:class:`BucketConfig`:

- ``capacity``: the burst ceiling, the most tokens a bucket can hold;
- ``refill_rate``: tokens added per second, accrued continuously.

A bucket starts full the first time its key is seen.  Time is never read
from a clock: callers pass ``now`` (seconds, any monotonic origin) so results
are reproducible.  Time may not run backwards for a key, and a request may
not cost more than the capacity, since it could never be granted.

:class:`TokenBucketLimiter` keeps the per-key state; :func:`simulate` replays
request records in chronological order (ties keep input order).  Invalid
arguments and malformed records raise :class:`ValueError`.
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
    "refill_tokens",
    "simulate",
    "wait_seconds",
]


def _number(value: object, field: str, *, positive: bool = False) -> float:
    """Return ``value`` as a finite float, rejecting bools and non-numbers."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a number, got {value!r}")
    try:
        number = float(value)
    except OverflowError:
        raise ValueError(f"{field} must be finite, got {value!r}") from None
    if not math.isfinite(number):
        raise ValueError(f"{field} must be finite, got {value!r}")
    if positive and number <= 0:
        raise ValueError(f"{field} must be positive, got {value!r}")
    if number < 0:
        raise ValueError(f"{field} must not be negative, got {value!r}")
    return number


def _key(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"key must be a non-empty string, got {value!r}")
    return value


@dataclass(frozen=True)
class BucketConfig:
    """Burst ceiling and refill rate shared by every bucket of a limiter."""

    capacity: float
    refill_rate: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "capacity", _number(self.capacity, "capacity", positive=True))
        object.__setattr__(
            self, "refill_rate", _number(self.refill_rate, "refill_rate", positive=True)
        )


@dataclass(frozen=True)
class BucketState:
    """Tokens held by ``key`` as of ``updated_at``."""

    key: str
    tokens: float
    updated_at: float


@dataclass(frozen=True)
class Decision:
    """Outcome of one request; ``wait_seconds`` is 0.0 when ``allowed``."""

    key: str
    at: float
    cost: float
    allowed: bool
    tokens_remaining: float
    wait_seconds: float


def refill_tokens(tokens: float, elapsed: float, config: BucketConfig) -> float:
    """Return ``tokens`` after ``elapsed`` seconds of refill, capped at capacity."""
    tokens = _number(tokens, "tokens")
    if tokens > config.capacity:
        raise ValueError(f"tokens must not exceed capacity {config.capacity}, got {tokens!r}")
    elapsed = _number(elapsed, "elapsed")
    return min(config.capacity, tokens + elapsed * config.refill_rate)


def wait_seconds(tokens: float, cost: float, config: BucketConfig) -> float:
    """Return the seconds until a bucket holding ``tokens`` can pay ``cost``."""
    tokens = _number(tokens, "tokens")
    if tokens > config.capacity:
        raise ValueError(f"tokens must not exceed capacity {config.capacity}, got {tokens!r}")
    cost = _cost(cost, config)
    if tokens >= cost:
        return 0.0
    return (cost - tokens) / config.refill_rate


def _cost(value: object, config: BucketConfig) -> float:
    cost = _number(value, "cost", positive=True)
    if cost > config.capacity:
        raise ValueError(f"cost must not exceed capacity {config.capacity}, got {value!r}")
    return cost


class TokenBucketLimiter:
    """Independent token buckets keyed by string, all sharing one config."""

    def __init__(self, config: BucketConfig) -> None:
        if not isinstance(config, BucketConfig):
            raise ValueError(f"config must be a BucketConfig, got {config!r}")
        self.config = config
        self._buckets: dict[str, BucketState] = {}

    def _advance(self, key: object, now: object) -> BucketState:
        """Return the refilled state of ``key`` at ``now`` without storing it."""
        name = _key(key)
        at = _number(now, "now")
        current = self._buckets.get(name)
        if current is None:
            return BucketState(name, self.config.capacity, at)
        if at < current.updated_at:
            raise ValueError(
                f"now {at!r} is earlier than the last update {current.updated_at!r} for key {name!r}"
            )
        tokens = refill_tokens(current.tokens, at - current.updated_at, self.config)
        return BucketState(name, tokens, at)

    def peek(self, key: str, now: float) -> float:
        """Return the tokens ``key`` would hold at ``now``; state is unchanged."""
        return self._advance(key, now).tokens

    def wait_time(self, key: str, now: float, cost: float = 1) -> float:
        """Return the seconds from ``now`` until ``key`` can pay ``cost``."""
        return wait_seconds(self._advance(key, now).tokens, cost, self.config)

    def acquire(self, key: str, now: float, cost: float = 1) -> Decision:
        """Take ``cost`` tokens from ``key`` at ``now`` if available.

        A denied request consumes nothing but still records the refill, so
        later calls cannot move back before ``now``.
        """
        state = self._advance(key, now)
        price = _cost(cost, self.config)
        wait = wait_seconds(state.tokens, price, self.config)
        allowed = wait == 0.0
        tokens = state.tokens - price if allowed else state.tokens
        self._buckets[state.key] = BucketState(state.key, tokens, state.updated_at)
        return Decision(state.key, state.updated_at, price, allowed, tokens, wait)

    def snapshot(self) -> tuple[BucketState, ...]:
        """Return the stored state of every key, sorted by key."""
        return tuple(self._buckets[name] for name in sorted(self._buckets))


def simulate(config: BucketConfig, requests: Iterable[Mapping[str, object]]) -> list[Decision]:
    """Replay request records against a fresh limiter and return each decision.

    Each record is a mapping with ``key`` (non-empty string), ``at`` (seconds)
    and optional ``cost`` (default 1).  Records are processed in order of
    ``at``; ties keep input order.  Every record is validated before any is
    processed, so a malformed record anywhere raises without partial output.
    """
    parsed: list[tuple[float, int, str, float]] = []
    for index, record in enumerate(requests):
        if not isinstance(record, Mapping):
            raise ValueError(f"request {index} must be a mapping, got {record!r}")
        unknown = set(record) - {"key", "at", "cost"}
        if unknown:
            raise ValueError(f"request {index} has unknown fields {sorted(map(str, unknown))}")
        if "key" not in record or "at" not in record:
            raise ValueError(f"request {index} must have 'key' and 'at'")
        key = _key(record["key"])
        at = _number(record["at"], "at")
        cost = _cost(record.get("cost", 1), config)
        parsed.append((at, index, key, cost))

    limiter = TokenBucketLimiter(config)
    return [limiter.acquire(key, at, cost) for at, _, key, cost in sorted(parsed)]
