"""Deterministic multi-key token bucket rate limiter (variant d30a-041).

Time is an integer count of abstract ticks supplied by the caller; the module
never reads a clock, so identical call sequences always produce identical
results.  Each key owns an independent bucket that starts full.

Refill math: a bucket gains ``refill_amount`` tokens for every whole
``refill_interval`` ticks that elapse, capped at ``capacity``.  Partial
intervals carry over, so no refill is lost to rounding.

Burst ceiling: a single request may never cost more than ``max_request_cost``
tokens (defaults to ``capacity``), so one caller cannot exceed the bucket size
in one call.

Only the standard library is used.  Invalid arguments raise ``TypeError`` when
the type is wrong and ``ValueError`` when the value is out of range.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

__all__ = [
    "AcquireResult",
    "BucketConfig",
    "KeyBucketSnapshot",
    "MultiKeyTokenBucket",
    "refill_state",
]


def _check_int(name: str, value: object, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _check_key(key: object) -> str:
    if not isinstance(key, str):
        raise TypeError(f"key must be a str, got {type(key).__name__}")
    if not key:
        raise ValueError("key must be a non-empty string")
    return key


@dataclass(frozen=True)
class BucketConfig:
    """Immutable limits shared by every key of a limiter.

    ``capacity``: maximum tokens a bucket can hold (and its initial level).
    ``refill_amount``: tokens added per completed refill interval.
    ``refill_interval``: length of one refill interval in ticks.
    ``max_request_cost``: burst ceiling for one request; ``None`` means
    ``capacity``.  It must not exceed ``capacity``.
    """

    capacity: int
    refill_amount: int
    refill_interval: int
    max_request_cost: Optional[int] = None
    _resolved_max_cost: int = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        capacity = _check_int("capacity", self.capacity, 1)
        _check_int("refill_amount", self.refill_amount, 1)
        _check_int("refill_interval", self.refill_interval, 1)
        if self.max_request_cost is None:
            max_cost = capacity
        else:
            max_cost = _check_int("max_request_cost", self.max_request_cost, 1)
            if max_cost > capacity:
                raise ValueError(
                    f"max_request_cost ({max_cost}) must not exceed capacity ({capacity})"
                )
        object.__setattr__(self, "_resolved_max_cost", max_cost)

    @property
    def effective_max_request_cost(self) -> int:
        """The burst ceiling in use (``capacity`` when none was configured)."""
        return self._resolved_max_cost


@dataclass(frozen=True)
class AcquireResult:
    """Outcome of :meth:`MultiKeyTokenBucket.try_acquire`.

    ``retry_after`` is 0 when allowed, otherwise the ticks until ``cost``
    tokens will be available.
    """

    key: str
    allowed: bool
    cost: int
    remaining: int
    retry_after: int


@dataclass(frozen=True)
class KeyBucketSnapshot:
    """Read-only view of one key's bucket at a given tick."""

    key: str
    tokens: int
    updated_at: int


def refill_state(
    tokens: int, updated_at: int, now: int, config: BucketConfig
) -> Tuple[int, int]:
    """Return ``(tokens, updated_at)`` after refilling up to tick ``now``.

    Only whole intervals are credited; ``updated_at`` advances by the number of
    intervals consumed so the remainder carries into the next refill.
    """
    _check_int("tokens", tokens, 0)
    _check_int("updated_at", updated_at, 0)
    _check_int("now", now, 0)
    if now < updated_at:
        raise ValueError(f"now ({now}) is earlier than last update ({updated_at})")
    intervals = (now - updated_at) // config.refill_interval
    if intervals == 0:
        return tokens, updated_at
    credited = min(config.capacity, tokens + intervals * config.refill_amount)
    if credited == config.capacity:
        # Full bucket: leftover partial time is irrelevant, restart the clock.
        return credited, now
    return credited, updated_at + intervals * config.refill_interval


class MultiKeyTokenBucket:
    """Rate limiter holding one token bucket per key, all sharing one config."""

    def __init__(self, config: BucketConfig) -> None:
        if not isinstance(config, BucketConfig):
            raise TypeError(
                f"config must be a BucketConfig, got {type(config).__name__}"
            )
        self._config = config
        self._buckets: Dict[str, Tuple[int, int]] = {}

    @property
    def config(self) -> BucketConfig:
        return self._config

    def __len__(self) -> int:
        return len(self._buckets)

    def _refreshed(self, key: str, now: int) -> Tuple[int, int]:
        _check_key(key)
        _check_int("now", now, 0)
        if key not in self._buckets:
            # New keys start full at the tick they are first seen.
            return self._config.capacity, now
        tokens, updated_at = self._buckets[key]
        return refill_state(tokens, updated_at, now, self._config)

    def available(self, key: str, now: int) -> int:
        """Tokens available to ``key`` at tick ``now`` (does not consume)."""
        tokens, _ = self._refreshed(key, now)
        return tokens

    def wait_time(self, key: str, now: int, cost: int = 1) -> int:
        """Ticks from ``now`` until ``cost`` tokens are available to ``key``.

        Returns 0 when the request would be allowed right now.  Does not
        consume tokens.
        """
        tokens, updated_at = self._refreshed(key, now)
        return self._wait_from(tokens, updated_at, now, self._validate_cost_bounded(cost))

    def _validate_cost_bounded(self, cost: object) -> int:
        value = _check_int("cost", cost, 1)
        if value > self._config.effective_max_request_cost:
            raise ValueError(
                f"cost ({value}) exceeds burst ceiling "
                f"({self._config.effective_max_request_cost})"
            )
        return value

    def _wait_from(self, tokens: int, updated_at: int, now: int, cost: int) -> int:
        if tokens >= cost:
            return 0
        cfg = self._config
        needed_intervals = -(-(cost - tokens) // cfg.refill_amount)  # ceiling division
        return updated_at + needed_intervals * cfg.refill_interval - now

    def try_acquire(self, key: str, now: int, cost: int = 1) -> AcquireResult:
        """Consume ``cost`` tokens from ``key`` if available at tick ``now``.

        A denied request does not consume tokens but does advance the refill
        clock to ``now``.
        """
        value = self._validate_cost_bounded(cost)
        tokens, updated_at = self._refreshed(key, now)
        if tokens >= value:
            tokens -= value
            allowed, retry = True, 0
        else:
            allowed = False
            retry = self._wait_from(tokens, updated_at, now, value)
        self._buckets[key] = (tokens, updated_at)
        return AcquireResult(
            key=key, allowed=allowed, cost=value, remaining=tokens, retry_after=retry
        )

    def snapshot(self, now: int) -> Tuple[KeyBucketSnapshot, ...]:
        """Refilled view of every known key at tick ``now``, sorted by key."""
        _check_int("now", now, 0)
        out = []
        for key in sorted(self._buckets):
            tokens, updated_at = refill_state(*self._buckets[key], now, self._config)
            out.append(KeyBucketSnapshot(key=key, tokens=tokens, updated_at=updated_at))
        return tuple(out)
