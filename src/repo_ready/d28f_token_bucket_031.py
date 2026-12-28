"""Deterministic multi-key token bucket rate limiter with burst ceilings.

Pure standard library.  Time is never read from the system clock: every call
takes an explicit ``now`` in seconds, so the same sequence of calls always
yields the same results.

- :class:`BucketConfig` describes one bucket: ``rate`` tokens refilled per
  second and a ``burst`` ceiling (the bucket capacity, also its initial fill).
- :class:`MultiKeyTokenBucket` keeps one bucket per key.  Keys without an
  explicit override use the default config.
- :func:`refill_tokens` and :func:`wait_seconds` are the pure refill and
  wait-time formulas used by the limiter.
- :func:`replay` runs validated request records in deterministic order.

Clock rules: ``now`` must never move backwards across calls on one limiter.
Invalid input raises :class:`TypeError` for a wrong type and
:class:`ValueError` for a wrong value.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "MAX_BURST",
    "AcquireResult",
    "BucketConfig",
    "MultiKeyTokenBucket",
    "RequestRecord",
    "refill_tokens",
    "replay",
    "validate_now",
    "wait_seconds",
]

# Largest burst accepted.  Kept within the range where every integer is an
# exact float, so token arithmetic stays exact for whole-token costs.
MAX_BURST = 2**53


def _check_real(name: str, value: object) -> float:
    """Return ``value`` as a finite float, rejecting bools and non-numbers."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} is too large to represent") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {number!r}")
    return number


def _check_key(key: object) -> str:
    if not isinstance(key, str):
        raise TypeError(f"key must be a str, got {type(key).__name__}")
    if not key:
        raise ValueError("key must be a non-empty string")
    return key


def _check_int(name: str, value: object, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}, got {value}")
    return value


def validate_now(now: object, last: float | None = None) -> float:
    """Validate a clock reading and, if ``last`` is given, that it is not earlier."""
    value = _check_real("now", now)
    if last is not None and value < last:
        raise ValueError(f"now must not move backwards: {value!r} < {last!r}")
    return value


@dataclass(frozen=True)
class BucketConfig:
    """Refill rate in tokens per second and the burst ceiling (capacity)."""

    rate: float
    burst: int

    def __post_init__(self) -> None:
        rate = _check_real("rate", self.rate)
        if rate <= 0:
            raise ValueError(f"rate must be greater than 0, got {rate!r}")
        burst = _check_int("burst", self.burst, 1, MAX_BURST)
        object.__setattr__(self, "rate", rate)
        object.__setattr__(self, "burst", burst)


@dataclass(frozen=True)
class AcquireResult:
    """Outcome of one acquire attempt.

    ``retry_after`` is the seconds until the request would be allowed; it is
    ``0.0`` when ``allowed`` is true.  ``tokens_remaining`` is the fill after
    the attempt.
    """

    key: str
    allowed: bool
    tokens_remaining: float
    retry_after: float


@dataclass(frozen=True)
class RequestRecord:
    """One validated request for :func:`replay`."""

    key: str
    now: float
    cost: int = 1

    def __post_init__(self) -> None:
        _check_key(self.key)
        _check_real("now", self.now)
        _check_int("cost", self.cost, 1, MAX_BURST)


def refill_tokens(tokens: float, elapsed: float, rate: float, burst: int) -> float:
    """Return the fill after ``elapsed`` seconds, capped at ``burst``."""
    tokens = _check_real("tokens", tokens)
    elapsed = _check_real("elapsed", elapsed)
    rate = _check_real("rate", rate)
    burst = _check_int("burst", burst, 1, MAX_BURST)
    if tokens < 0 or tokens > burst:
        raise ValueError(f"tokens must be between 0 and burst ({burst}), got {tokens!r}")
    if elapsed < 0:
        raise ValueError(f"elapsed must not be negative, got {elapsed!r}")
    if rate <= 0:
        raise ValueError(f"rate must be greater than 0, got {rate!r}")
    return min(float(burst), tokens + elapsed * rate)


def wait_seconds(tokens: float, cost: int, rate: float) -> float:
    """Seconds until ``cost`` tokens are available from a fill of ``tokens``."""
    tokens = _check_real("tokens", tokens)
    rate = _check_real("rate", rate)
    cost = _check_int("cost", cost, 1, MAX_BURST)
    if tokens < 0:
        raise ValueError(f"tokens must not be negative, got {tokens!r}")
    if rate <= 0:
        raise ValueError(f"rate must be greater than 0, got {rate!r}")
    if tokens >= cost:
        return 0.0
    return (cost - tokens) / rate


@dataclass
class _Bucket:
    tokens: float
    updated_at: float


@dataclass
class MultiKeyTokenBucket:
    """Rate limiter holding one token bucket per key.

    ``default`` applies to every key not listed in ``overrides``.  Each bucket
    starts full.  The clock is shared: ``now`` may not decrease across calls.
    """

    default: BucketConfig
    overrides: Mapping[str, BucketConfig] = field(default_factory=dict)
    _buckets: dict[str, _Bucket] = field(default_factory=dict, init=False, repr=False)
    _clock: float | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.default, BucketConfig):
            raise TypeError("default must be a BucketConfig")
        if not isinstance(self.overrides, Mapping):
            raise TypeError("overrides must be a mapping of key to BucketConfig")
        checked: dict[str, BucketConfig] = {}
        for key, config in self.overrides.items():
            checked_key = _check_key(key)
            if not isinstance(config, BucketConfig):
                raise TypeError(f"override for {checked_key!r} must be a BucketConfig")
            checked[checked_key] = config
        self.overrides = checked

    def config_for(self, key: str) -> BucketConfig:
        """Return the config that governs ``key``."""
        key = _check_key(key)
        return self.overrides.get(key, self.default)

    def _check_clock(self, now: object) -> float:
        return validate_now(now, self._clock)

    def _level(self, key: str, now: float) -> tuple[float, BucketConfig]:
        """Return the refilled fill for ``key`` at ``now`` without mutating state."""
        config = self.config_for(key)
        bucket = self._buckets.get(key)
        if bucket is None:
            return float(config.burst), config
        tokens = refill_tokens(
            bucket.tokens, now - bucket.updated_at, config.rate, config.burst
        )
        return tokens, config

    def available(self, key: str, now: object) -> float:
        """Tokens available for ``key`` at ``now``; does not consume or advance the clock."""
        key = _check_key(key)
        at = validate_now(now, self._clock)
        tokens, _ = self._level(key, at)
        return tokens

    def wait_time(self, key: str, now: object, cost: object = 1) -> float:
        """Seconds until ``cost`` tokens would be available; does not consume."""
        key = _check_key(key)
        at = validate_now(now, self._clock)
        tokens, config = self._level(key, at)
        checked_cost = _check_int("cost", cost, 1, config.burst)
        return wait_seconds(tokens, checked_cost, config.rate)

    def acquire(self, key: str, now: object, cost: object = 1) -> AcquireResult:
        """Try to take ``cost`` tokens from ``key`` at ``now``.

        A denied request consumes nothing.  The clock advances to ``now``
        whether or not the request is allowed.
        """
        key = _check_key(key)
        at = self._check_clock(now)
        tokens, config = self._level(key, at)
        checked_cost = _check_int("cost", cost, 1, config.burst)
        self._clock = at
        if tokens >= checked_cost:
            tokens -= checked_cost
            allowed, retry = True, 0.0
        else:
            allowed = False
            retry = wait_seconds(tokens, checked_cost, config.rate)
        self._buckets[key] = _Bucket(tokens=tokens, updated_at=at)
        return AcquireResult(
            key=key, allowed=allowed, tokens_remaining=tokens, retry_after=retry
        )

    def snapshot(self) -> tuple[tuple[str, float], ...]:
        """Stored fills as ``(key, tokens)`` pairs sorted by key."""
        return tuple(
            (key, self._buckets[key].tokens) for key in sorted(self._buckets)
        )

    def reset(self, key: str) -> bool:
        """Forget ``key`` so its bucket starts full again. Returns True if it existed."""
        key = _check_key(key)
        return self._buckets.pop(key, None) is not None


def _coerce_record(item: Any, index: int) -> RequestRecord:
    if isinstance(item, RequestRecord):
        return item
    if not isinstance(item, Mapping):
        raise TypeError(f"record {index} must be a RequestRecord or mapping")
    allowed = {"key", "now", "cost"}
    unknown = set(item) - allowed
    if unknown:
        raise ValueError(f"record {index} has unknown fields: {sorted(map(str, unknown))}")
    if "key" not in item or "now" not in item:
        raise ValueError(f"record {index} needs 'key' and 'now'")
    try:
        return RequestRecord(
            key=item["key"], now=item["now"], cost=item.get("cost", 1)
        )
    except (TypeError, ValueError) as exc:
        raise type(exc)(f"record {index}: {exc}") from exc


def replay(
    limiter: MultiKeyTokenBucket, records: Iterable[Any]
) -> tuple[AcquireResult, ...]:
    """Validate and apply request records in deterministic order.

    Each record is a :class:`RequestRecord` or a mapping with ``key``, ``now``
    and optional ``cost``.  Records are applied sorted by ``(now, key)``; ties
    keep their input order.  Every record is validated before any is applied,
    so a malformed record leaves the limiter unchanged.
    """
    if not isinstance(limiter, MultiKeyTokenBucket):
        raise TypeError("limiter must be a MultiKeyTokenBucket")
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise TypeError("records must be an iterable of request records")
    coerced = [_coerce_record(item, i) for i, item in enumerate(records)]
    order = sorted(range(len(coerced)), key=lambda i: (coerced[i].now, coerced[i].key, i))
    if coerced:
        validate_now(coerced[order[0]].now, limiter._clock)
    for rec in coerced:
        _check_int("cost", rec.cost, 1, limiter.config_for(rec.key).burst)
    results = []
    for i in order:
        rec = coerced[i]
        results.append(limiter.acquire(rec.key, rec.now, rec.cost))
    return tuple(results)
