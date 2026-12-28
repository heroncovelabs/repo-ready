"""Deterministic multi-key token bucket rate limiter (variant d28f-171).

Each key owns an independent bucket that holds at most ``capacity`` tokens
(the burst ceiling) and regains ``refill_rate`` tokens per second.  Time is
never read from a clock: every call passes ``now`` explicitly, so results are
fully reproducible.  A new key starts with a full bucket at the time it is
first seen, and time must never move backwards for a key.

The pure helpers :func:`refill` and :func:`wait_time` expose the underlying
math; :class:`TokenBucketLimiter` tracks state per key, and :func:`simulate`
replays a batch of request records in deterministic order.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

_REQUEST_FIELDS = frozenset({"key", "at", "cost"})


def _number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _key(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError("key must be a string")
    if not value.strip():
        raise ValueError("key must be a non-empty string")
    return value


@dataclass(frozen=True)
class BucketConfig:
    """Burst ceiling (``capacity`` tokens) and refill speed (tokens/second)."""

    capacity: float
    refill_rate: float

    def __post_init__(self) -> None:
        capacity = _number(self.capacity, "capacity")
        refill_rate = _number(self.refill_rate, "refill_rate")
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        if refill_rate < 0:
            raise ValueError("refill_rate must not be negative")
        object.__setattr__(self, "capacity", capacity)
        object.__setattr__(self, "refill_rate", refill_rate)


@dataclass(frozen=True)
class BucketState:
    """Tokens available in a bucket as of ``updated_at`` seconds."""

    tokens: float
    updated_at: float

    def __post_init__(self) -> None:
        tokens = _number(self.tokens, "tokens")
        updated_at = _number(self.updated_at, "updated_at")
        if tokens < 0:
            raise ValueError("tokens must not be negative")
        object.__setattr__(self, "tokens", tokens)
        object.__setattr__(self, "updated_at", updated_at)


@dataclass(frozen=True)
class Decision:
    """Outcome of one acquire attempt.

    ``wait_seconds`` is ``0.0`` when allowed, otherwise the time until enough
    tokens accumulate (``math.inf`` if the bucket never refills).
    """

    key: str
    allowed: bool
    tokens_remaining: float
    wait_seconds: float


def refill(state: BucketState, config: BucketConfig, now: float) -> BucketState:
    """Return ``state`` advanced to ``now``, capped at the burst ceiling."""
    now = _number(now, "now")
    elapsed = now - state.updated_at
    if elapsed < 0:
        raise ValueError("now must not be earlier than the last update")
    tokens = min(config.capacity, state.tokens + elapsed * config.refill_rate)
    return BucketState(tokens=tokens, updated_at=now)


def wait_time(tokens: float, cost: float, config: BucketConfig) -> float:
    """Seconds until a bucket holding ``tokens`` can pay ``cost``.

    Returns ``0.0`` when affordable now and ``math.inf`` when the bucket does
    not refill.  Raises ``ValueError`` when ``cost`` exceeds the burst ceiling,
    since such a request can never succeed.
    """
    tokens = _number(tokens, "tokens")
    cost = _validate_cost(cost, config)
    deficit = cost - tokens
    if deficit <= 0:
        return 0.0
    if config.refill_rate == 0:
        return math.inf
    return deficit / config.refill_rate


def _validate_cost(cost: object, config: BucketConfig) -> float:
    value = _number(cost, "cost")
    if value <= 0:
        raise ValueError("cost must be positive")
    if value > config.capacity:
        raise ValueError("cost exceeds bucket capacity")
    return value


class TokenBucketLimiter:
    """Independent token buckets keyed by string, sharing one default config.

    ``overrides`` assigns a different :class:`BucketConfig` to specific keys.
    """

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
                raise TypeError("override must be a BucketConfig")
            checked[_key(key)] = override
        self._config = config
        self._overrides = checked
        self._states: dict[str, BucketState] = {}

    def config_for(self, key: str) -> BucketConfig:
        """Return the configuration that applies to ``key``."""
        return self._overrides.get(_key(key), self._config)

    def _current(self, key: str, now: float) -> BucketState:
        config = self.config_for(key)
        now = _number(now, "now")
        state = self._states.get(key)
        if state is None:
            return BucketState(tokens=config.capacity, updated_at=now)
        return refill(state, config, now)

    def available(self, key: str, now: float) -> float:
        """Tokens ``key`` could spend at ``now`` without changing state."""
        return self._current(key, now).tokens

    def wait_time(self, key: str, now: float, cost: float = 1.0) -> float:
        """Seconds from ``now`` until ``key`` can pay ``cost``."""
        state = self._current(key, now)
        return wait_time(state.tokens, cost, self.config_for(key))

    def try_acquire(self, key: str, now: float, cost: float = 1.0) -> Decision:
        """Spend ``cost`` tokens for ``key`` at ``now`` if available.

        A rejected request still advances the bucket's refill clock but does
        not consume tokens.
        """
        config = self.config_for(key)
        cost = _validate_cost(cost, config)
        state = self._current(key, now)
        if state.tokens >= cost:
            state = BucketState(tokens=state.tokens - cost, updated_at=state.updated_at)
            self._states[key] = state
            return Decision(key, True, state.tokens, 0.0)
        self._states[key] = state
        return Decision(key, False, state.tokens, wait_time(state.tokens, cost, config))

    def snapshot(self) -> tuple[tuple[str, BucketState], ...]:
        """Return every tracked bucket's last recorded state, sorted by key."""
        return tuple(sorted(self._states.items()))


def _parse_request(record: object, index: int) -> tuple[str, float, float]:
    if not isinstance(record, Mapping):
        raise TypeError(f"request {index} must be a mapping")
    unknown = set(record) - _REQUEST_FIELDS
    if unknown:
        raise ValueError(f"request {index} has unknown fields: {sorted(map(str, unknown))}")
    for field in ("key", "at"):
        if field not in record:
            raise ValueError(f"request {index} is missing '{field}'")
    try:
        key = _key(record["key"])
        at = _number(record["at"], "at")
        cost = _number(record.get("cost", 1.0), "cost")
    except (TypeError, ValueError) as exc:
        raise type(exc)(f"request {index}: {exc}") from None
    return key, at, cost


def simulate(
    limiter: TokenBucketLimiter, requests: Iterable[Mapping[str, object]]
) -> list[Decision]:
    """Replay request records against ``limiter`` in timestamp order.

    Each record is a mapping with ``key`` (str), ``at`` (seconds) and an
    optional ``cost`` (default ``1``).  Records are sorted by ``at``; ties keep
    their input order.  All records are validated before any is applied, so a
    malformed batch leaves the limiter untouched.
    """
    parsed = [_parse_request(record, index) for index, record in enumerate(requests)]
    for index, (key, _, cost) in enumerate(parsed):
        try:
            _validate_cost(cost, limiter.config_for(key))
        except ValueError as exc:
            raise ValueError(f"request {index}: {exc}") from None
    ordered = sorted(parsed, key=lambda request: request[1])
    return [limiter.try_acquire(key, at, cost) for key, at, cost in ordered]
