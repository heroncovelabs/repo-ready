"""Deterministic multi-key token bucket rate limiter (variant d29a-181).

``TokenBucketLimiter`` keeps one bucket per string key. Each bucket starts
full and holds at most ``TokenBucketConfig.capacity`` tokens, which is the
burst ceiling. Tokens refill at ``refill_amount`` tokens every
``refill_period`` ticks, where a tick is any non-negative integer clock
value supplied by the caller.

All arithmetic is exact integer arithmetic. Internally a bucket stores its
level in *units*: one token equals ``refill_period`` units and each tick adds
``refill_amount`` units. This avoids floating point drift, so identical inputs
always produce identical results.

Errors: a value of the wrong type raises ``TypeError``. A right-typed value
that is out of range or malformed raises ``ValueError``. ``bool`` is not
accepted where an integer is expected.

Only the Python standard library is used.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "AcquireResult",
    "BucketState",
    "TokenBucketConfig",
    "TokenBucketLimiter",
]


def _check_int(name: str, value: object, minimum: int) -> int:
    if type(value) is not int:
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _check_key(key: object) -> str:
    if type(key) is not str:
        raise TypeError(f"key must be a str, got {type(key).__name__}")
    if not key:
        raise ValueError("key must be a non-empty string")
    return key


@dataclass(frozen=True)
class TokenBucketConfig:
    """Bucket parameters shared by every key.

    ``capacity`` is the burst ceiling in tokens (>= 1). ``refill_amount`` is
    the number of tokens added per refill period (>= 1), and ``refill_period``
    is the period length in ticks (>= 1).
    """

    capacity: int
    refill_amount: int = 1
    refill_period: int = 1

    def __post_init__(self) -> None:
        _check_int("capacity", self.capacity, 1)
        _check_int("refill_amount", self.refill_amount, 1)
        _check_int("refill_period", self.refill_period, 1)

    @property
    def capacity_units(self) -> int:
        return self.capacity * self.refill_period


@dataclass(frozen=True)
class BucketState:
    """Stored state of one key's bucket.

    ``units`` is the current level in units (0 <= units <= capacity *
    refill_period) and ``updated_at`` is the tick at which it was last
    refilled.
    """

    key: str
    units: int
    updated_at: int

    def __post_init__(self) -> None:
        _check_key(self.key)
        _check_int("units", self.units, 0)
        _check_int("updated_at", self.updated_at, 0)


@dataclass(frozen=True)
class AcquireResult:
    """Outcome of one ``acquire`` call.

    ``allowed`` is True when the tokens were taken. ``remaining`` is the whole
    number of tokens left after the call. ``retry_after`` is the number of
    ticks to wait before ``cost`` tokens could be taken (0 when allowed).
    """

    key: str
    allowed: bool
    remaining: int
    retry_after: int


class TokenBucketLimiter:
    """Multi-key token bucket limiter with burst ceilings and wait estimates.

    Every method that takes ``now`` requires an int tick that is not earlier
    than the last tick seen for that key. Keys are created lazily, full, on
    first use.
    """

    def __init__(self, config: TokenBucketConfig) -> None:
        if not isinstance(config, TokenBucketConfig):
            raise TypeError("config must be a TokenBucketConfig")
        self._config = config
        self._buckets: dict[str, BucketState] = {}

    @classmethod
    def from_states(
        cls, config: TokenBucketConfig, states: Iterable[BucketState]
    ) -> TokenBucketLimiter:
        """Build a limiter from stored records, validating every record."""
        if not isinstance(config, TokenBucketConfig):
            raise TypeError("config must be a TokenBucketConfig")
        limiter = cls(config)
        try:
            records = list(states)
        except TypeError as exc:
            raise TypeError("states must be an iterable of BucketState") from exc
        for record in records:
            if not isinstance(record, BucketState):
                raise TypeError(
                    f"every state must be a BucketState, got {type(record).__name__}"
                )
            if record.units > config.capacity_units:
                raise ValueError(
                    f"units {record.units} for key {record.key!r} exceed capacity"
                )
            if record.key in limiter._buckets:
                raise ValueError(f"duplicate state for key {record.key!r}")
            limiter._buckets[record.key] = record
        return limiter

    @property
    def config(self) -> TokenBucketConfig:
        return self._config

    def _refilled_units(self, key: str, now: int) -> tuple[int, int]:
        """Return ``(units, updated_at)`` for ``key`` refilled up to ``now``."""
        _check_key(key)
        _check_int("now", now, 0)
        cap = self._config.capacity_units
        state = self._buckets.get(key)
        if state is None:
            return cap, now
        if now < state.updated_at:
            raise ValueError(
                f"now {now} is earlier than last tick {state.updated_at} for key {key!r}"
            )
        elapsed = now - state.updated_at
        units = min(cap, state.units + elapsed * self._config.refill_amount)
        return units, now

    def available(self, key: str, now: int) -> int:
        """Return the whole tokens available for ``key`` at tick ``now``."""
        units, _ = self._refilled_units(key, now)
        return units // self._config.refill_period

    def wait_time(self, key: str, now: int, cost: int = 1) -> int:
        """Ticks to wait from ``now`` until ``cost`` tokens are available (0 if now)."""
        _check_int("cost", cost, 1)
        if cost > self._config.capacity:
            raise ValueError(
                f"cost {cost} exceeds burst capacity {self._config.capacity}"
            )
        units, _ = self._refilled_units(key, now)
        needed = cost * self._config.refill_period
        deficit = needed - units
        if deficit <= 0:
            return 0
        return -(-deficit // self._config.refill_amount)

    def acquire(self, key: str, now: int, cost: int = 1) -> AcquireResult:
        """Take ``cost`` tokens for ``key`` at tick ``now`` if enough are available."""
        _check_int("cost", cost, 1)
        if cost > self._config.capacity:
            raise ValueError(
                f"cost {cost} exceeds burst capacity {self._config.capacity}"
            )
        units, updated_at = self._refilled_units(key, now)
        period = self._config.refill_period
        needed = cost * period
        if units >= needed:
            units -= needed
            allowed = True
            retry_after = 0
        else:
            allowed = False
            retry_after = -(-(needed - units) // self._config.refill_amount)
        self._buckets[key] = BucketState(key=key, units=units, updated_at=updated_at)
        return AcquireResult(
            key=key,
            allowed=allowed,
            remaining=units // period,
            retry_after=retry_after,
        )

    def snapshot(self) -> tuple[BucketState, ...]:
        """Return all stored bucket states sorted by key."""
        return tuple(self._buckets[key] for key in sorted(self._buckets))
