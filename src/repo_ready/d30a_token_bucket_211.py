"""Deterministic multi-key token bucket rate limiter (variant d30a-211).

Pure standard library.  No clock is ever read: the caller injects every
timestamp, in seconds, so identical inputs always give identical results.

Each key has its own bucket.  ``capacity`` is the burst ceiling, ``refill_rate``
the tokens added per second (``0`` never refills) and ``initial_tokens`` the
level at the first use of the key (default: full).  A bucket holds
``min(capacity, tokens + elapsed * refill_rate)`` tokens.  The arithmetic is
exact on the decimal form of each number (``0.1`` means one tenth); only the
reported values are floats.

A wait estimate is ``0.0`` when the cost is available now, ``None`` when it
never will be (cost above ``capacity``, or no refill), and otherwise the delay
in seconds, rounded up so that retrying at ``now + wait`` succeeds if nothing
else consumes from the bucket first.  It is ``inf`` beyond the float range.

Every invalid input raises :class:`TokenBucketError`.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import MISSING, dataclass, fields
from fractions import Fraction
from typing import TypeVar

__all__ = [
    "BucketConfig",
    "Decision",
    "Request",
    "TokenBucketError",
    "TokenBucketLimiter",
    "process_requests",
]


class TokenBucketError(ValueError):
    """Raised for any invalid configuration, request or timestamp."""


def _check_key(key: object) -> None:
    if not isinstance(key, str) or not key.strip():
        raise TokenBucketError(f"key must be a non-blank string, got {key!r}")


def _check_number(value: object, field: str, *, positive: bool = False) -> None:
    """Require a finite int or float that is ``>= 0`` (``> 0`` if ``positive``)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TokenBucketError(f"{field} must be a number, got {value!r}")
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite:
        raise TokenBucketError(f"{field} must be finite")
    if value < 0 or (positive and value == 0):
        bound = "> 0" if positive else ">= 0"
        raise TokenBucketError(f"{field} must be {bound}, got {value!r}")


def _exact(value: float) -> Fraction:
    if isinstance(value, int):
        return Fraction(value)
    return Fraction(float.__repr__(value))


@dataclass(frozen=True)
class BucketConfig:
    """Limits of one key's bucket."""

    key: str
    capacity: float
    refill_rate: float
    initial_tokens: float | None = None

    def __post_init__(self) -> None:
        _check_key(self.key)
        _check_number(self.capacity, "capacity", positive=True)
        _check_number(self.refill_rate, "refill_rate")
        if self.initial_tokens is not None:
            _check_number(self.initial_tokens, "initial_tokens")
            if self.initial_tokens > self.capacity:
                raise TokenBucketError("initial_tokens must not exceed capacity")


@dataclass(frozen=True)
class Request:
    """A demand for ``cost`` tokens from ``key`` at ``timestamp`` seconds."""

    key: str
    timestamp: float
    cost: float = 1

    def __post_init__(self) -> None:
        _check_key(self.key)
        _check_number(self.timestamp, "timestamp")
        _check_number(self.cost, "cost", positive=True)


@dataclass(frozen=True)
class Decision:
    """Outcome of one request; a denied request consumes nothing."""

    key: str
    timestamp: float
    cost: float
    allowed: bool
    tokens_remaining: float
    wait_seconds: float | None


_Record = TypeVar("_Record", BucketConfig, Request)


def _record(item: object, cls: type[_Record]) -> _Record:
    """Return ``item`` as ``cls``, accepting a mapping with exactly its fields."""
    if isinstance(item, cls):
        return item
    if not isinstance(item, Mapping):
        raise TokenBucketError(f"expected {cls.__name__} or mapping, got {item!r}")
    known = {f.name for f in fields(cls)}
    required = {f.name for f in fields(cls) if f.default is MISSING}
    unknown = [name for name in item if name not in known]
    missing = sorted(required - set(item))
    if unknown or missing:
        raise TokenBucketError(
            f"malformed {cls.__name__}: unknown fields {unknown}, missing fields {missing}"
        )
    return cls(**item)


def _records(items: object, cls: type[_Record]) -> list[_Record]:
    if isinstance(items, (str, bytes, Mapping)) or not isinstance(items, Iterable):
        raise TokenBucketError(f"expected an iterable of {cls.__name__}, got {items!r}")
    return [_record(item, cls) for item in items]


def _wait_seconds(
    config: BucketConfig, tokens: Fraction, cost: float, now: float
) -> float | None:
    need = _exact(cost)
    if need > _exact(config.capacity):
        return None
    if tokens >= need:
        return 0.0
    if config.refill_rate == 0:
        return None
    ready = _exact(now) + (need - tokens) / _exact(config.refill_rate)
    try:
        target = float(ready)
    except OverflowError:
        return math.inf
    # Float rounding must never land the retry before the exact ready time.
    while math.isfinite(target) and _exact(target) < ready:
        target = math.nextafter(target, math.inf)
    wait = target - now
    while now + wait < target:
        wait = math.nextafter(wait, math.inf)
    return wait


class TokenBucketLimiter:
    """Token buckets for a fixed set of keys.

    Configs are :class:`BucketConfig` objects or mappings of their fields, with
    unique keys.  Timestamps must not go backwards within a key.
    """

    def __init__(self, configs: Iterable[BucketConfig | Mapping[str, object]]) -> None:
        self._configs: dict[str, BucketConfig] = {}
        for config in _records(configs, BucketConfig):
            if config.key in self._configs:
                raise TokenBucketError(f"duplicate key: {config.key!r}")
            self._configs[config.key] = config
        # key -> (tokens, time of last acquire attempt); absent until first use
        self._state: dict[str, tuple[Fraction, Fraction]] = {}

    def keys(self) -> tuple[str, ...]:
        """Return the configured keys in sorted order."""
        return tuple(sorted(self._configs))

    def _refilled(self, request: Request) -> tuple[BucketConfig, Fraction]:
        config = self._configs.get(request.key)
        if config is None:
            raise TokenBucketError(f"unknown key: {request.key!r}")
        if request.key not in self._state:
            initial = config.initial_tokens
            return config, _exact(config.capacity if initial is None else initial)
        tokens, last = self._state[request.key]
        elapsed = _exact(request.timestamp) - last
        if elapsed < 0:
            raise TokenBucketError(
                f"timestamp {request.timestamp!r} goes backwards for key {request.key!r}"
            )
        tokens += elapsed * _exact(config.refill_rate)
        return config, min(tokens, _exact(config.capacity))

    def available(self, key: str, *, now: float) -> float:
        """Return the tokens ``key`` holds at ``now``, without changing state."""
        return float(self._refilled(Request(key, now))[1])

    def wait_time(self, key: str, *, now: float, cost: float = 1) -> float | None:
        """Estimate the wait for ``cost`` tokens, without changing state."""
        config, tokens = self._refilled(Request(key, now, cost))
        return _wait_seconds(config, tokens, cost, now)

    def try_acquire(self, key: str, *, now: float, cost: float = 1) -> Decision:
        """Consume ``cost`` tokens if ``key`` holds them at ``now``."""
        config, tokens = self._refilled(Request(key, now, cost))
        allowed = tokens >= _exact(cost)
        if allowed:
            tokens -= _exact(cost)
        # After a grant nothing is left to wait for.
        wait = 0.0 if allowed else _wait_seconds(config, tokens, cost, now)
        self._state[key] = (tokens, _exact(now))
        return Decision(key, now, cost, allowed, float(tokens), wait)


def process_requests(
    configs: Iterable[BucketConfig | Mapping[str, object]],
    requests: Iterable[Request | Mapping[str, object]],
) -> list[Decision]:
    """Run ``requests`` through fresh buckets and return their decisions.

    Requests are handled and returned in ``(timestamp, key, cost)`` order, so
    the result does not depend on the input order.  All records are validated,
    including their keys, before any is handled.  No requests give ``[]``.
    """
    limiter = TokenBucketLimiter(configs)
    parsed = _records(requests, Request)
    known = set(limiter.keys())
    for request in parsed:
        if request.key not in known:
            raise TokenBucketError(f"unknown key: {request.key!r}")
    parsed.sort(key=lambda r: (_exact(r.timestamp), r.key, _exact(r.cost)))
    return [limiter.try_acquire(r.key, now=r.timestamp, cost=r.cost) for r in parsed]
