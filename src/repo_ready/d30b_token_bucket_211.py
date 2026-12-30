"""Deterministic multi-key token bucket rate limiter (variant d30b-211).

Pure standard library.  Every bucket is described by a :class:`BucketConfig`:

- ``capacity``: the burst ceiling, the most tokens a bucket can hold;
- ``refill_rate``: tokens added per second, capped at ``capacity``.

Time is never read from a clock: every call takes an explicit ``now`` in
seconds, so results depend only on the inputs.  A bucket starts full the
first time its key is seen, and ``now`` must never move backwards for a key.

:class:`TokenBucketLimiter` keeps one bucket per key, with optional per-key
config overrides.  :func:`replay` validates a batch of request records and
runs them through a fresh limiter in chronological order (ties keep input
order).  :func:`refill_tokens` and :func:`wait_seconds` expose the underlying
refill and wait-time math.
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
    "replay",
    "wait_seconds",
]

_RECORD_FIELDS = frozenset({"key", "at", "cost"})


def _number(value: object, field: str, *, positive: bool = False) -> float:
    """Return ``value`` as a finite non-negative float or raise ``ValueError``."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a number, got {value!r}")
    try:
        result = float(value)
    except OverflowError:
        raise ValueError(f"{field} must be finite, got {value!r}") from None
    if not math.isfinite(result):
        raise ValueError(f"{field} must be finite, got {value!r}")
    if result < 0 or (positive and result == 0):
        bound = "positive" if positive else "non-negative"
        raise ValueError(f"{field} must be {bound}, got {value!r}")
    return result


def _key(value: object) -> str:
    """Return ``value`` if it is a non-empty key without surrounding whitespace."""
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
        object.__setattr__(self, "capacity", _number(self.capacity, "capacity", positive=True))
        object.__setattr__(
            self, "refill_rate", _number(self.refill_rate, "refill_rate", positive=True)
        )


@dataclass(frozen=True)
class BucketState:
    """Tokens held by one key's bucket as of ``updated_at``."""

    key: str
    tokens: float
    updated_at: float


@dataclass(frozen=True)
class Decision:
    """Outcome of one acquire attempt.

    ``tokens`` is the balance after the attempt; ``wait_seconds`` is 0 when
    allowed, otherwise how long until ``cost`` tokens will be available.
    """

    key: str
    at: float
    cost: float
    allowed: bool
    tokens: float
    wait_seconds: float


def refill_tokens(tokens: float, elapsed: float, config: BucketConfig) -> float:
    """Return the balance after ``elapsed`` seconds of refill, capped at capacity."""
    tokens = _number(tokens, "tokens")
    elapsed = _number(elapsed, "elapsed")
    if tokens > config.capacity:
        raise ValueError(f"tokens {tokens!r} exceed capacity {config.capacity!r}")
    return min(config.capacity, tokens + elapsed * config.refill_rate)


def wait_seconds(tokens: float, cost: float, config: BucketConfig) -> float:
    """Return seconds until a bucket holding ``tokens`` can pay ``cost``.

    Raises ``ValueError`` if ``cost`` exceeds the burst ceiling, since such a
    request can never succeed.
    """
    tokens = _number(tokens, "tokens")
    cost = _number(cost, "cost", positive=True)
    if tokens > config.capacity:
        raise ValueError(f"tokens {tokens!r} exceed capacity {config.capacity!r}")
    if cost > config.capacity:
        raise ValueError(f"cost {cost!r} exceeds capacity {config.capacity!r}")
    if tokens >= cost:
        return 0.0
    return (cost - tokens) / config.refill_rate


class TokenBucketLimiter:
    """One token bucket per key, driven by caller-supplied timestamps."""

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
        """Return the config that applies to ``key``."""
        return self._overrides.get(_key(key), self._default)

    def peek(self, key: str, now: float) -> BucketState:
        """Return ``key``'s refilled state at ``now`` without recording it."""
        key = _key(key)
        now = _number(now, "now")
        config = self.config_for(key)
        state = self._states.get(key)
        if state is None:
            return BucketState(key, config.capacity, now)
        if now < state.updated_at:
            raise ValueError(
                f"now {now!r} is earlier than last update {state.updated_at!r} for {key!r}"
            )
        return BucketState(key, refill_tokens(state.tokens, now - state.updated_at, config), now)

    def wait_time(self, key: str, now: float, cost: float = 1) -> float:
        """Return seconds from ``now`` until ``key`` can pay ``cost``."""
        state = self.peek(key, now)
        return wait_seconds(state.tokens, cost, self.config_for(key))

    def try_acquire(self, key: str, now: float, cost: float = 1) -> Decision:
        """Spend ``cost`` tokens from ``key`` at ``now`` if the balance allows."""
        state = self.peek(key, now)
        wait = wait_seconds(state.tokens, cost, self.config_for(key))
        cost = float(cost)
        tokens = state.tokens - cost if wait == 0 else state.tokens
        self._states[state.key] = BucketState(state.key, tokens, state.updated_at)
        return Decision(state.key, state.updated_at, cost, wait == 0, tokens, wait)

    def snapshot(self) -> list[BucketState]:
        """Return the recorded state of every seen key, sorted by key."""
        return [self._states[key] for key in sorted(self._states)]


def _record(index: int, record: object) -> tuple[str, float, float]:
    """Validate one request record into ``(key, at, cost)``."""
    if not isinstance(record, Mapping):
        raise ValueError(f"record {index} must be a mapping, got {record!r}")
    unknown = set(record) - _RECORD_FIELDS
    if unknown:
        raise ValueError(f"record {index} has unknown fields {sorted(map(str, unknown))}")
    for field in ("key", "at"):
        if field not in record:
            raise ValueError(f"record {index} is missing {field!r}")
    try:
        return (
            _key(record["key"]),
            _number(record["at"], "at"),
            _number(record.get("cost", 1), "cost", positive=True),
        )
    except ValueError as error:
        raise ValueError(f"record {index}: {error}") from None


def replay(
    default: BucketConfig,
    records: Iterable[Mapping[str, object]],
    *,
    overrides: Mapping[str, BucketConfig] | None = None,
) -> list[Decision]:
    """Run request records through a fresh limiter in chronological order.

    Each record needs ``key`` and ``at`` and may set ``cost`` (default 1).
    All records are validated before any is applied; records with equal
    ``at`` are applied in input order.
    """
    requests = [_record(index, record) for index, record in enumerate(records)]
    requests.sort(key=lambda request: request[1])
    limiter = TokenBucketLimiter(default, overrides=overrides)
    return [limiter.try_acquire(key, at, cost) for key, at, cost in requests]
