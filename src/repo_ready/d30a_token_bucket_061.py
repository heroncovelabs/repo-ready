"""Deterministic multi-key token bucket rate limiter (variant d30a-061).

Every bucket is tracked independently by a string key.  A bucket holds at
most ``capacity`` tokens and refills at ``refill_per_second`` tokens per
second.  A single request may not cost more than ``burst`` tokens, which is
the per-request burst ceiling.

All arithmetic is integer arithmetic.  Token levels are stored in
milli-tokens and time is an integer number of milliseconds supplied by the
caller, so identical inputs always produce identical results.  No clock is
read and no randomness is used.  Only the standard library is used.

Public API:

* :class:`TokenBucketPolicy` - validated, immutable limiter parameters.
* :class:`BucketRecord` - one serialisable bucket state (key, level, time).
* :class:`AcquireResult` - outcome of :meth:`MultiKeyTokenBucket.try_acquire`.
* :class:`MultiKeyTokenBucket` - the limiter itself.
* :func:`estimate_wait_ms` - pure wait-time estimate for a given level.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "AcquireResult",
    "BucketRecord",
    "MILLI",
    "MultiKeyTokenBucket",
    "TokenBucketPolicy",
    "estimate_wait_ms",
]

MILLI = 1000
"""Milli-tokens per token; levels are stored as ``tokens * MILLI``."""


def _require_int(name: str, value: object, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _require_key(key: object) -> str:
    if not isinstance(key, str):
        raise TypeError(f"key must be a str, got {type(key).__name__}")
    if not key:
        raise ValueError("key must be a non-empty string")
    return key


@dataclass(frozen=True)
class TokenBucketPolicy:
    """Limiter parameters shared by all keys.

    ``capacity`` is the maximum number of stored tokens.  ``refill_per_second``
    is the refill rate.  ``burst`` is the largest cost one request may take
    and defaults to ``capacity``; it must not exceed ``capacity``.
    """

    capacity: int
    refill_per_second: int
    burst: int | None = None

    def __post_init__(self) -> None:
        capacity = _require_int("capacity", self.capacity, 1)
        _require_int("refill_per_second", self.refill_per_second, 1)
        if self.burst is None:
            object.__setattr__(self, "burst", capacity)
        else:
            burst = _require_int("burst", self.burst, 1)
            if burst > capacity:
                raise ValueError(
                    f"burst ({burst}) must not exceed capacity ({capacity})"
                )

    @property
    def capacity_milli(self) -> int:
        return self.capacity * MILLI


@dataclass(frozen=True)
class BucketRecord:
    """Serialisable state of one bucket.

    ``level_milli`` is the stored level in milli-tokens and ``updated_ms`` is
    the time at which that level was last brought up to date.
    """

    key: str
    level_milli: int
    updated_ms: int

    def __post_init__(self) -> None:
        _require_key(self.key)
        _require_int("level_milli", self.level_milli, 0)
        _require_int("updated_ms", self.updated_ms, 0)


@dataclass(frozen=True)
class AcquireResult:
    """Outcome of one acquire attempt.

    ``remaining`` is the whole-token level left after the attempt.
    ``retry_after_ms`` is 0 when allowed, otherwise the milliseconds to wait
    until the request would be allowed.
    """

    key: str
    allowed: bool
    cost: int
    remaining: int
    retry_after_ms: int


def _check_cost(cost: object, policy: TokenBucketPolicy) -> int:
    value = _require_int("cost", cost, 1)
    if value > policy.burst:  # type: ignore[operator]
        raise ValueError(
            f"cost ({value}) exceeds burst ceiling ({policy.burst})"
        )
    return value


def estimate_wait_ms(
    level_milli: int, cost: int, policy: TokenBucketPolicy
) -> int:
    """Return the milliseconds until ``cost`` tokens are available.

    ``level_milli`` is the level at the moment of the estimate, already
    brought up to date.  The result is 0 when the cost is covered now and is
    rounded up so that waiting that long is always sufficient.
    """
    if not isinstance(policy, TokenBucketPolicy):
        raise TypeError("policy must be a TokenBucketPolicy")
    _require_int("level_milli", level_milli, 0)
    if level_milli > policy.capacity_milli:
        raise ValueError("level_milli exceeds policy capacity")
    value = _check_cost(cost, policy)
    deficit = value * MILLI - level_milli
    if deficit <= 0:
        return 0
    return -(-deficit // policy.refill_per_second)


class MultiKeyTokenBucket:
    """Rate limiter that keeps one token bucket per key.

    A key that has not been seen starts with a full bucket.  Time must never
    move backwards for a key: a call with ``now_ms`` earlier than that key's
    last update raises ``ValueError``.
    """

    def __init__(self, policy: TokenBucketPolicy) -> None:
        if not isinstance(policy, TokenBucketPolicy):
            raise TypeError("policy must be a TokenBucketPolicy")
        self._policy = policy
        self._levels: dict[str, tuple[int, int]] = {}

    @property
    def policy(self) -> TokenBucketPolicy:
        return self._policy

    def __len__(self) -> int:
        return len(self._levels)

    def keys(self) -> tuple[str, ...]:
        """Return all tracked keys in sorted order."""
        return tuple(sorted(self._levels))

    def _current_level(self, key: str, now_ms: int) -> tuple[int, int]:
        """Return ``(level_milli, updated_ms)`` for ``key`` at ``now_ms``."""
        _require_int("now_ms", now_ms, 0)
        if key not in self._levels:
            return self._policy.capacity_milli, now_ms
        level, updated = self._levels[key]
        if now_ms < updated:
            raise ValueError(
                f"now_ms ({now_ms}) is earlier than last update ({updated}) "
                f"for key {key!r}"
            )
        elapsed = now_ms - updated
        refilled = level + elapsed * self._policy.refill_per_second
        return min(refilled, self._policy.capacity_milli), now_ms

    def available(self, key: str, now_ms: int) -> int:
        """Return the whole tokens available for ``key`` at ``now_ms``."""
        _require_key(key)
        level, _ = self._current_level(key, now_ms)
        return level // MILLI

    def wait_time_ms(self, key: str, cost: int = 1, *, now_ms: int) -> int:
        """Return how long ``key`` must wait before ``cost`` tokens are free.

        This does not consume tokens.  Returns 0 if the request would be
        allowed now.
        """
        _require_key(key)
        _check_cost(cost, self._policy)
        level, _ = self._current_level(key, now_ms)
        return estimate_wait_ms(level, cost, self._policy)

    def try_acquire(self, key: str, cost: int = 1, *, now_ms: int) -> AcquireResult:
        """Take ``cost`` tokens from ``key`` if available at ``now_ms``.

        The refill is always persisted, so a denied attempt still advances the
        bucket's clock.  Denied attempts never remove tokens.
        """
        _require_key(key)
        _check_cost(cost, self._policy)
        level, updated = self._current_level(key, now_ms)
        cost_milli = cost * MILLI
        if level >= cost_milli:
            level -= cost_milli
            allowed = True
            retry = 0
        else:
            allowed = False
            retry = estimate_wait_ms(level, cost, self._policy)
        self._levels[key] = (level, updated)
        return AcquireResult(
            key=key,
            allowed=allowed,
            cost=cost,
            remaining=level // MILLI,
            retry_after_ms=retry,
        )

    def export_records(self) -> tuple[BucketRecord, ...]:
        """Return the state of every key, sorted by key."""
        return tuple(
            BucketRecord(key=k, level_milli=lvl, updated_ms=upd)
            for k, (lvl, upd) in sorted(self._levels.items())
        )

    def load_records(self, records: Iterable[BucketRecord]) -> None:
        """Replace all tracked state with ``records``.

        Every record must be a :class:`BucketRecord`.  Duplicate keys and
        levels above the policy capacity are rejected, and the existing state
        is left unchanged when validation fails.
        """
        if isinstance(records, (str, bytes, Mapping)) or not isinstance(
            records, Iterable
        ):
            raise TypeError("records must be an iterable of BucketRecord")
        loaded: dict[str, tuple[int, int]] = {}
        for record in records:
            if not isinstance(record, BucketRecord):
                raise TypeError(
                    "every record must be a BucketRecord, got "
                    f"{type(record).__name__}"
                )
            if record.key in loaded:
                raise ValueError(f"duplicate record for key {record.key!r}")
            if record.level_milli > self._policy.capacity_milli:
                raise ValueError(
                    f"level_milli for key {record.key!r} exceeds capacity"
                )
            loaded[record.key] = (record.level_milli, record.updated_ms)
        self._levels = loaded
