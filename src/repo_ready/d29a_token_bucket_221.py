"""Deterministic multi-key token bucket rate limiter (variant d29a-221).

Each key owns an independent bucket with:

* ``rate``      refill rate in tokens per second (finite, > 0),
* ``capacity``  burst ceiling: the maximum number of tokens a bucket holds
                (finite, > 0),
* ``initial``   tokens available at construction (finite, 0 <= initial <=
                capacity); defaults to ``capacity``.

Time is never read from a clock.  Every operation takes an explicit ``now``
in seconds (finite, non-negative).  Time must not move backwards for a key.
Refill is ``tokens = min(capacity, tokens + elapsed * rate)``.

Invalid arguments raise :class:`TokenBucketError` (a ``ValueError``) for bad
values, ``TypeError`` for wrong types, and :class:`UnknownBucketKeyError` for
unknown keys.  Numeric inputs are checked for type before any comparison, so
``bool`` values, strings and out-of-range integers are rejected cleanly.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "AcquireResult",
    "BucketSpec",
    "BucketState",
    "MultiKeyTokenBucket",
    "TokenBucketError",
    "UnknownBucketKeyError",
]


class TokenBucketError(ValueError):
    """Raised when a bucket spec, state or argument is invalid."""


class UnknownBucketKeyError(TokenBucketError, KeyError):
    """Raised when an operation names a key with no configured bucket."""

    def __str__(self) -> str:  # KeyError would otherwise repr() the message
        return ValueError.__str__(self)


@dataclass(frozen=True)
class BucketSpec:
    """Configuration of one bucket."""

    key: str
    rate: float
    capacity: float
    initial: float


@dataclass(frozen=True)
class BucketState:
    """Bucket contents as of ``updated_at`` (before any refill to a later time)."""

    key: str
    tokens: float
    updated_at: float


@dataclass(frozen=True)
class AcquireResult:
    """Outcome of :meth:`MultiKeyTokenBucket.try_acquire`.

    ``retry_after_s`` is 0.0 when allowed, otherwise the seconds from ``now``
    until enough tokens will have refilled for ``cost``.
    """

    key: str
    allowed: bool
    cost: float
    tokens_remaining: float
    retry_after_s: float


def _check_key(key: Any, what: str = "key") -> str:
    if not isinstance(key, str):
        raise TypeError(f"{what} must be a str, got {type(key).__name__}")
    if not key:
        raise TokenBucketError(f"{what} must be a non-empty string")
    return key


def _check_number(value: Any, what: str) -> float:
    """Return ``value`` as a finite float; reject bools, non-numbers and overflow."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{what} must be a real number, got {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError as exc:
        raise TokenBucketError(f"{what} is too large to be finite") from exc
    if not math.isfinite(number):
        raise TokenBucketError(f"{what} must be finite")
    return number


def _check_positive(value: Any, what: str) -> float:
    number = _check_number(value, what)
    if number <= 0.0:
        raise TokenBucketError(f"{what} must be greater than 0")
    return number


def _check_time(value: Any, what: str = "now") -> float:
    number = _check_number(value, what)
    if number < 0.0:
        raise TokenBucketError(f"{what} must be non-negative")
    return number


def make_spec(record: Any) -> BucketSpec:
    """Validate a mapping ``{"key", "rate", "capacity"[, "initial"]}`` into a spec.

    Unknown extra fields are rejected so typos in configuration are not
    silently ignored.
    """
    if not isinstance(record, Mapping):
        raise TypeError(f"bucket record must be a mapping, got {type(record).__name__}")
    allowed = {"key", "rate", "capacity", "initial"}
    extra = set(record.keys()) - allowed
    if extra:
        names = ", ".join(sorted(str(name) for name in extra))
        raise TokenBucketError(f"unknown bucket record field(s): {names}")
    for required in ("key", "rate", "capacity"):
        if required not in record:
            raise TokenBucketError(f"bucket record is missing '{required}'")
    key = _check_key(record["key"])
    rate = _check_positive(record["rate"], f"rate for key {key!r}")
    capacity = _check_positive(record["capacity"], f"capacity for key {key!r}")
    if record.get("initial") is None:
        initial = capacity
    else:
        initial = _check_number(record["initial"], f"initial for key {key!r}")
        if initial < 0.0 or initial > capacity:
            raise TokenBucketError(
                f"initial for key {key!r} must be within [0, capacity]"
            )
    return BucketSpec(key=key, rate=rate, capacity=capacity, initial=initial)


class MultiKeyTokenBucket:
    """A set of independent token buckets addressed by key.

    ``specs`` is an iterable of :class:`BucketSpec` or mapping records (see
    :func:`make_spec`).  Duplicate keys are rejected.
    """

    def __init__(self, specs: Iterable[BucketSpec | Mapping[str, Any]]) -> None:
        if isinstance(specs, (str, bytes, Mapping)) or not isinstance(specs, Iterable):
            raise TypeError("specs must be an iterable of bucket records")
        self._specs: dict[str, BucketSpec] = {}
        self._tokens: dict[str, float] = {}
        self._updated: dict[str, float] = {}
        for item in specs:
            spec = item if isinstance(item, BucketSpec) else make_spec(item)
            if not isinstance(spec, BucketSpec):  # pragma: no cover - defensive
                raise TypeError("specs must contain BucketSpec or mapping records")
            _check_key(spec.key)
            if spec.key in self._specs:
                raise TokenBucketError(f"duplicate bucket key {spec.key!r}")
            # Re-validate instances built by hand, not only mapping records.
            checked = make_spec(
                {
                    "key": spec.key,
                    "rate": spec.rate,
                    "capacity": spec.capacity,
                    "initial": spec.initial,
                }
            )
            self._specs[checked.key] = checked
            self._tokens[checked.key] = checked.initial
            self._updated[checked.key] = 0.0

    # ----- helpers -------------------------------------------------------
    def _spec(self, key: Any) -> BucketSpec:
        _check_key(key)
        try:
            return self._specs[key]
        except KeyError:
            raise UnknownBucketKeyError(f"unknown bucket key {key!r}") from None

    def _refilled(self, key: str, now: float) -> float:
        spec = self._specs[key]
        last = self._updated[key]
        if now < last:
            raise TokenBucketError(
                f"now must not move backwards for key {key!r} "
                f"(last seen {last!r}, got {now!r})"
            )
        tokens = self._tokens[key] + (now - last) * spec.rate
        return min(spec.capacity, tokens)

    @staticmethod
    def _check_cost(cost: Any, spec: BucketSpec) -> float:
        value = _check_positive(cost, "cost")
        if value > spec.capacity:
            raise TokenBucketError(
                f"cost {value!r} exceeds capacity {spec.capacity!r} "
                f"for key {spec.key!r}"
            )
        return value

    # ----- public API ----------------------------------------------------
    @property
    def keys(self) -> tuple[str, ...]:
        """Configured keys in sorted order."""
        return tuple(sorted(self._specs))

    def spec(self, key: str) -> BucketSpec:
        """Return the configuration for ``key``."""
        return self._spec(key)

    def state(self, key: str, now: float) -> BucketState:
        """Return the refilled token count for ``key`` at ``now``.

        Does not consume tokens, but advances the stored refill point.
        """
        spec = self._spec(key)
        now_f = _check_time(now)
        tokens = self._refilled(spec.key, now_f)
        self._tokens[spec.key] = tokens
        self._updated[spec.key] = now_f
        return BucketState(key=spec.key, tokens=tokens, updated_at=now_f)

    def wait_time(self, key: str, now: float, cost: float = 1.0) -> float:
        """Seconds from ``now`` until ``cost`` tokens are available (0.0 if now)."""
        spec = self._spec(key)
        now_f = _check_time(now)
        value = self._check_cost(cost, spec)
        tokens = self._refilled(spec.key, now_f)
        if tokens >= value:
            return 0.0
        return (value - tokens) / spec.rate

    def try_acquire(self, key: str, now: float, cost: float = 1.0) -> AcquireResult:
        """Consume ``cost`` tokens if available; otherwise leave the bucket filled."""
        spec = self._spec(key)
        now_f = _check_time(now)
        value = self._check_cost(cost, spec)
        tokens = self._refilled(spec.key, now_f)
        self._updated[spec.key] = now_f
        if tokens >= value:
            tokens -= value
            self._tokens[spec.key] = tokens
            return AcquireResult(
                key=spec.key,
                allowed=True,
                cost=value,
                tokens_remaining=tokens,
                retry_after_s=0.0,
            )
        self._tokens[spec.key] = tokens
        return AcquireResult(
            key=spec.key,
            allowed=False,
            cost=value,
            tokens_remaining=tokens,
            retry_after_s=(value - tokens) / spec.rate,
        )

    def snapshot(self, now: float) -> tuple[BucketState, ...]:
        """Refilled states of every bucket at ``now``, sorted by key."""
        now_f = _check_time(now)
        for key in self.keys:
            self.state(key, now_f)
        return tuple(
            BucketState(key=key, tokens=self._tokens[key], updated_at=now_f)
            for key in self.keys
        )
