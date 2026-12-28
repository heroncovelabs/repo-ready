"""Deterministic multi-key token bucket rate limiter (variant d28f-011).

Pure standard library.  A :class:`TokenBucketLimiter` holds one bucket per
configured key.  Each bucket is described by a :class:`BucketSpec`:

- ``key``: non-empty string identifying the bucket;
- ``rate``: tokens refilled per second, finite and greater than zero;
- ``burst``: the burst ceiling, the most tokens a bucket can hold, an int >= 1.

A bucket starts full (``burst`` tokens) the first time it is used.  Time is
never read from the system clock: every call takes an explicit ``now`` in
seconds.  Refill is ``tokens = min(burst, tokens + (now - last) * rate)``, so
the same sequence of calls always gives the same results.

:meth:`TokenBucketLimiter.acquire` consumes ``cost`` tokens when enough are
available and otherwise leaves the bucket unchanged apart from refilling it.
:meth:`TokenBucketLimiter.wait_time` estimates how many seconds until ``cost``
tokens are available.

Records given as mappings with exactly the fields ``key``, ``rate`` and
``burst`` can be turned into specs with :func:`specs_from_records`.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "AcquireResult",
    "BucketSpec",
    "TokenBucketLimiter",
    "specs_from_records",
]

RECORD_FIELDS = frozenset({"key", "rate", "burst"})


def _check_number(name: str, value: object) -> float:
    """Return ``value`` as a finite float, rejecting bools and non-numbers."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, not {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} is too large to be a finite number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def _check_key(key: object) -> str:
    if not isinstance(key, str):
        raise TypeError(f"key must be a str, not {type(key).__name__}")
    if not key:
        raise ValueError("key must be a non-empty string")
    return key


@dataclass(frozen=True, slots=True)
class BucketSpec:
    """Configuration of one bucket: its key, refill rate and burst ceiling."""

    key: str
    rate: float
    burst: int

    def __post_init__(self) -> None:
        _check_key(self.key)
        rate = _check_number("rate", self.rate)
        if rate <= 0:
            raise ValueError(f"rate must be greater than zero, got {self.rate!r}")
        if isinstance(self.burst, bool) or not isinstance(self.burst, int):
            raise TypeError(
                f"burst must be an int, not {type(self.burst).__name__}"
            )
        if self.burst < 1:
            raise ValueError(f"burst must be at least 1, got {self.burst!r}")
        _check_number("burst", self.burst)
        object.__setattr__(self, "rate", rate)


@dataclass(frozen=True, slots=True)
class AcquireResult:
    """Outcome of :meth:`TokenBucketLimiter.acquire`.

    ``remaining`` is the number of tokens left after the call.  When the
    request is denied, ``retry_after`` is the number of seconds to wait before
    ``cost`` tokens will be available, and it is ``0.0`` when allowed.
    """

    key: str
    allowed: bool
    remaining: float
    retry_after: float


@dataclass(slots=True)
class _Bucket:
    tokens: float
    last: float


class TokenBucketLimiter:
    """Rate limiter with one independent token bucket per key."""

    def __init__(self, specs: Iterable[BucketSpec]) -> None:
        if isinstance(specs, (str, bytes, Mapping)) or not isinstance(specs, Iterable):
            raise TypeError("specs must be an iterable of BucketSpec")
        table: dict[str, BucketSpec] = {}
        for spec in specs:
            if not isinstance(spec, BucketSpec):
                raise TypeError(
                    f"every spec must be a BucketSpec, not {type(spec).__name__}"
                )
            if spec.key in table:
                raise ValueError(f"duplicate bucket key {spec.key!r}")
            table[spec.key] = spec
        self._specs: dict[str, BucketSpec] = table
        self._buckets: dict[str, _Bucket] = {}

    def keys(self) -> tuple[str, ...]:
        """Return the configured keys in sorted order."""
        return tuple(sorted(self._specs))

    def _spec(self, key: object) -> BucketSpec:
        _check_key(key)
        try:
            return self._specs[key]  # type: ignore[index]
        except KeyError:
            raise KeyError(f"unknown bucket key {key!r}") from None

    def _checked_cost(self, spec: BucketSpec, cost: object) -> float:
        value = _check_number("cost", cost)
        if value <= 0:
            raise ValueError(f"cost must be greater than zero, got {cost!r}")
        if value > spec.burst:
            raise ValueError(
                f"cost {cost!r} exceeds burst {spec.burst} for key {spec.key!r}"
            )
        return value

    def _refilled(self, spec: BucketSpec, now: object) -> tuple[_Bucket, float]:
        """Refill the bucket for ``spec`` up to ``now`` and return it."""
        instant = _check_number("now", now)
        bucket = self._buckets.get(spec.key)
        if bucket is None:
            bucket = _Bucket(tokens=float(spec.burst), last=instant)
            self._buckets[spec.key] = bucket
        if instant < bucket.last:
            raise ValueError(
                f"now must not go backwards for key {spec.key!r}: "
                f"{instant!r} < {bucket.last!r}"
            )
        elapsed = instant - bucket.last
        bucket.tokens = min(float(spec.burst), bucket.tokens + elapsed * spec.rate)
        bucket.last = instant
        return bucket, instant

    def available(self, key: str, now: float) -> float:
        """Return the tokens available for ``key`` at ``now``, consuming nothing."""
        spec = self._spec(key)
        bucket, _ = self._refilled(spec, now)
        return bucket.tokens

    def wait_time(self, key: str, now: float, cost: float = 1) -> float:
        """Return seconds from ``now`` until ``cost`` tokens are available.

        Returns ``0.0`` when the request would be allowed right now.  Consumes
        nothing; the bucket is only refilled up to ``now``.
        """
        spec = self._spec(key)
        needed = self._checked_cost(spec, cost)
        bucket, _ = self._refilled(spec, now)
        if bucket.tokens >= needed:
            return 0.0
        return (needed - bucket.tokens) / spec.rate

    def acquire(self, key: str, now: float, cost: float = 1) -> AcquireResult:
        """Take ``cost`` tokens from ``key`` at ``now`` if enough are available."""
        spec = self._spec(key)
        needed = self._checked_cost(spec, cost)
        bucket, _ = self._refilled(spec, now)
        if bucket.tokens >= needed:
            bucket.tokens -= needed
            return AcquireResult(
                key=spec.key,
                allowed=True,
                remaining=bucket.tokens,
                retry_after=0.0,
            )
        return AcquireResult(
            key=spec.key,
            allowed=False,
            remaining=bucket.tokens,
            retry_after=(needed - bucket.tokens) / spec.rate,
        )


def specs_from_records(records: Iterable[Mapping[str, object]]) -> tuple[BucketSpec, ...]:
    """Build bucket specs from mapping records with ``key``, ``rate``, ``burst``.

    Every record must be a mapping with exactly those fields.  Records are
    returned sorted by key, so the result does not depend on input order.
    """
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise TypeError("records must be an iterable of mappings")
    specs: list[BucketSpec] = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(
                f"record {index} must be a mapping, not {type(record).__name__}"
            )
        fields = set(record.keys())
        if fields != RECORD_FIELDS:
            missing = sorted(RECORD_FIELDS - fields, key=str)
            extra = sorted(fields - RECORD_FIELDS, key=str)
            raise ValueError(
                f"record {index} must have exactly {sorted(RECORD_FIELDS)}; "
                f"missing {missing}, unexpected {extra}"
            )
        specs.append(
            BucketSpec(key=record["key"], rate=record["rate"], burst=record["burst"])  # type: ignore[arg-type]
        )
    specs.sort(key=lambda spec: spec.key)
    return tuple(specs)
