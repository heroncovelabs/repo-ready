"""Deterministic multi-key token bucket rate limiter (variant d28f-021).

Each key owns a bucket that holds at most ``capacity`` tokens (the burst
ceiling) and regains ``refill_rate`` tokens per second, capped at the
ceiling.  A request of ``cost`` tokens is allowed when the bucket holds at
least that many tokens; otherwise the limiter reports how many seconds the
caller must wait before the request could succeed.

Time is never read from a clock: every call takes an explicit ``now`` in
seconds, and the limiter rejects time that moves backwards, so identical
call sequences always produce identical results.  Keys unseen so far start
with a full bucket.  Per-key limits can be loaded from plain mapping records
with :func:`parse_bucket_configs`.  Only the standard library is used.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "BucketConfig",
    "BucketSnapshot",
    "BucketState",
    "Decision",
    "TokenBucketLimiter",
    "parse_bucket_configs",
    "refill",
    "wait_time",
]


def _check_number(name: str, value: object, *, allow_zero: bool) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if number < 0 or (number == 0 and not allow_zero):
        bound = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} must be {bound}, got {value!r}")
    return number


def _check_key(key: object) -> str:
    if not isinstance(key, str):
        raise TypeError(f"key must be a str, got {type(key).__name__}")
    if not key:
        raise ValueError("key must be a non-empty string")
    return key


@dataclass(frozen=True)
class BucketConfig:
    """Burst ceiling (``capacity`` tokens) and ``refill_rate`` tokens/second."""

    capacity: float
    refill_rate: float

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "capacity", _check_number("capacity", self.capacity, allow_zero=False)
        )
        object.__setattr__(
            self,
            "refill_rate",
            _check_number("refill_rate", self.refill_rate, allow_zero=False),
        )


@dataclass(frozen=True)
class BucketState:
    """Tokens held by a bucket as of ``updated_at`` seconds."""

    tokens: float
    updated_at: float

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "tokens", _check_number("tokens", self.tokens, allow_zero=True)
        )
        object.__setattr__(
            self,
            "updated_at",
            _check_number("updated_at", self.updated_at, allow_zero=True),
        )


@dataclass(frozen=True)
class Decision:
    """Outcome of :meth:`TokenBucketLimiter.try_acquire`.

    ``remaining`` is the token count after the call; ``retry_after`` is ``0.0``
    when the request was allowed, otherwise the seconds until it would be.
    """

    key: str
    allowed: bool
    remaining: float
    retry_after: float


@dataclass(frozen=True)
class BucketSnapshot:
    """Refilled token count of one key at a point in time."""

    key: str
    tokens: float
    capacity: float


def refill(state: BucketState, config: BucketConfig, now: float) -> BucketState:
    """Return ``state`` advanced to ``now``, never exceeding the burst ceiling."""
    now = _check_number("now", now, allow_zero=True)
    if now < state.updated_at:
        raise ValueError(
            f"now ({now!r}) is earlier than the last update ({state.updated_at!r})"
        )
    gained = (now - state.updated_at) * config.refill_rate
    tokens = min(config.capacity, state.tokens + gained)
    return BucketState(tokens=tokens, updated_at=now)


def wait_time(
    state: BucketState, config: BucketConfig, now: float, cost: float = 1
) -> float:
    """Seconds from ``now`` until ``cost`` tokens are available (``0.0`` if already).

    Raises ``ValueError`` when ``cost`` exceeds the burst ceiling, since such a
    request can never succeed.
    """
    cost = _check_cost(cost, config)
    current = refill(state, config, now)
    deficit = cost - current.tokens
    if deficit <= 0:
        return 0.0
    return deficit / config.refill_rate


def _check_cost(cost: object, config: BucketConfig) -> float:
    number = _check_number("cost", cost, allow_zero=False)
    if number > config.capacity:
        raise ValueError(
            f"cost ({cost!r}) exceeds the burst ceiling ({config.capacity!r})"
        )
    return number


def parse_bucket_configs(
    records: Iterable[Mapping[str, object]],
) -> dict[str, BucketConfig]:
    """Build per-key configs from records with ``key``, ``capacity``, ``refill_rate``.

    The result is ordered by key.  Records that are not mappings, miss or add
    fields, or repeat a key raise ``TypeError``/``ValueError`` naming the index.
    """
    required = {"key", "capacity", "refill_rate"}
    configs: dict[str, BucketConfig] = {}
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(
                f"record {index} must be a mapping, got {type(record).__name__}"
            )
        fields = set(record)
        if fields != required:
            missing = sorted(required - fields, key=str)
            extra = sorted(fields - required, key=str)
            raise ValueError(
                f"record {index} has missing fields {missing} and unknown fields {extra}"
            )
        try:
            key = _check_key(record["key"])
            config = BucketConfig(
                capacity=record["capacity"],  # type: ignore[arg-type]
                refill_rate=record["refill_rate"],  # type: ignore[arg-type]
            )
        except (TypeError, ValueError) as exc:
            raise type(exc)(f"record {index}: {exc}") from exc
        if key in configs:
            raise ValueError(f"record {index}: duplicate key {key!r}")
        configs[key] = config
    return dict(sorted(configs.items()))


class TokenBucketLimiter:
    """Token buckets keyed by string, sharing a default config with overrides."""

    def __init__(
        self,
        default: BucketConfig,
        overrides: Mapping[str, BucketConfig] | None = None,
    ) -> None:
        if not isinstance(default, BucketConfig):
            raise TypeError("default must be a BucketConfig")
        self._default = default
        self._overrides: dict[str, BucketConfig] = {}
        for key, config in (overrides or {}).items():
            if not isinstance(config, BucketConfig):
                raise TypeError(f"override for {key!r} must be a BucketConfig")
            self._overrides[_check_key(key)] = config
        self._states: dict[str, BucketState] = {}
        self._last_now = 0.0

    def config_for(self, key: str) -> BucketConfig:
        """Return the config governing ``key``."""
        return self._overrides.get(_check_key(key), self._default)

    def keys(self) -> tuple[str, ...]:
        """Keys that have been touched so far, sorted."""
        return tuple(sorted(self._states))

    def tokens(self, key: str, now: float) -> float:
        """Tokens available to ``key`` at ``now``."""
        return self._advance(key, now).tokens

    def wait_time(self, key: str, now: float, cost: float = 1) -> float:
        """Seconds from ``now`` until ``key`` can spend ``cost`` tokens."""
        config = self.config_for(key)
        cost = _check_cost(cost, config)
        state = self._advance(key, now)
        return wait_time(state, config, now, cost)

    def try_acquire(self, key: str, now: float, cost: float = 1) -> Decision:
        """Spend ``cost`` tokens from ``key`` if available; never partially."""
        config = self.config_for(key)
        cost = _check_cost(cost, config)
        state = self._advance(key, now)
        if state.tokens >= cost:
            state = BucketState(tokens=state.tokens - cost, updated_at=state.updated_at)
            self._states[key] = state
            return Decision(
                key=key, allowed=True, remaining=state.tokens, retry_after=0.0
            )
        retry_after = (cost - state.tokens) / config.refill_rate
        return Decision(
            key=key, allowed=False, remaining=state.tokens, retry_after=retry_after
        )

    def snapshot(self, now: float) -> tuple[BucketSnapshot, ...]:
        """Refilled state of every touched key at ``now``, sorted by key."""
        self._check_now(now)
        return tuple(
            BucketSnapshot(
                key=key,
                tokens=self._advance(key, now).tokens,
                capacity=self.config_for(key).capacity,
            )
            for key in self.keys()
        )

    def _check_now(self, now: float) -> float:
        now = _check_number("now", now, allow_zero=True)
        if now < self._last_now:
            raise ValueError(
                f"now ({now!r}) is earlier than the previous call ({self._last_now!r})"
            )
        self._last_now = now
        return now

    def _advance(self, key: str, now: float) -> BucketState:
        config = self.config_for(key)
        now = self._check_now(now)
        state = self._states.get(key)
        if state is None:
            state = BucketState(tokens=config.capacity, updated_at=now)
        else:
            state = refill(state, config, now)
        self._states[key] = state
        return state
