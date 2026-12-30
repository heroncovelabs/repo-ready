"""Deterministic multi-key token bucket rate limiter (variant d30b-241).

Every key owns a bucket that starts full, holds at most ``capacity`` tokens
(the burst ceiling) and gains ``refill_rate`` tokens per second.  No clock is
read: callers pass timestamps in seconds, so identical input always yields
identical output.  Numbers are taken at their shortest decimal spelling and
computed with exact fractions, so refills never drift (ten seconds at ``0.3``
tokens per second is exactly three tokens).

Invalid input raises :class:`TokenBucketError`.  Only the standard library is
used.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction

__all__ = [
    "MAX_VALUE",
    "MIN_VALUE",
    "BucketConfig",
    "Decision",
    "Request",
    "TokenBucketError",
    "TokenBucketLimiter",
    "simulate",
]

#: Smallest accepted capacity, refill rate and cost.
MIN_VALUE = 1e-9
#: Largest accepted capacity, refill rate, cost and timestamp.
MAX_VALUE = 1e12

_REQUIRED_FIELDS = frozenset({"key", "timestamp"})
_ALLOWED_FIELDS = _REQUIRED_FIELDS | {"cost"}


class TokenBucketError(ValueError):
    """Raised for any invalid configuration, request or timestamp."""


@dataclass(frozen=True)
class BucketConfig:
    """Burst ceiling and refill speed (tokens per second) of a bucket."""

    capacity: float
    refill_rate: float

    def __post_init__(self) -> None:
        _check_number("capacity", self.capacity, MIN_VALUE)
        _check_number("refill_rate", self.refill_rate, MIN_VALUE)


@dataclass(frozen=True)
class Request:
    """A request for ``cost`` tokens from the bucket of ``key``."""

    key: str
    timestamp: float
    cost: float = 1

    def __post_init__(self) -> None:
        _check_key(self.key)
        _check_number("timestamp", self.timestamp, 0)
        _check_number("cost", self.cost, MIN_VALUE)


@dataclass(frozen=True)
class Decision:
    """Outcome of one request.

    ``remaining`` is the token balance after the request.  ``retry_after`` is
    ``0.0`` when allowed, the seconds until enough tokens exist when denied,
    and ``None`` when ``cost`` exceeds the capacity and can never be met.
    """

    key: str
    timestamp: float
    cost: float
    allowed: bool
    remaining: float
    retry_after: float | None


class TokenBucketLimiter:
    """Independent token buckets per key, with optional per-key configs.

    Timestamps must not go backwards for a key; different keys are unrelated.
    """

    def __init__(
        self,
        config: BucketConfig,
        overrides: Mapping[str, BucketConfig] | None = None,
    ) -> None:
        if not isinstance(config, BucketConfig):
            raise TokenBucketError("config must be a BucketConfig")
        if overrides is not None and not isinstance(overrides, Mapping):
            raise TokenBucketError("overrides must be a mapping")
        self._default = config
        self._overrides = dict(overrides or {})
        for key, override in self._overrides.items():
            _check_key(key)
            if not isinstance(override, BucketConfig):
                raise TokenBucketError(f"override for {key!r} must be a BucketConfig")
        # key -> (exact token balance, exact timestamp of that balance)
        self._buckets: dict[str, tuple[Fraction, Fraction]] = {}

    def keys(self) -> tuple[str, ...]:
        """Return the keys that have made a request, sorted."""
        return tuple(sorted(self._buckets))

    def config_for(self, key: str) -> BucketConfig:
        """Return the config that applies to ``key``."""
        _check_key(key)
        return self._overrides.get(key, self._default)

    def available(self, key: str, now: float) -> float:
        """Return the tokens ``key`` has at ``now`` without changing state."""
        config = self.config_for(key)
        _check_number("timestamp", now, 0)
        return _round_down(self._refilled(key, config, _exact(now)))

    def wait_time(self, key: str, now: float, cost: float = 1) -> float | None:
        """Estimate the seconds until ``cost`` tokens exist, consuming nothing.

        Returns ``None`` if ``cost`` exceeds the capacity of the bucket.
        """
        request = Request(key, now, cost)
        config = self.config_for(key)
        tokens = self._refilled(key, config, _exact(request.timestamp))
        return _wait(config, tokens, _exact(request.cost))

    def consume(self, key: str, now: float, cost: float = 1) -> Decision:
        """Take ``cost`` tokens if available; a denied request takes none."""
        request = Request(key, now, cost)
        config = self.config_for(key)
        moment = _exact(request.timestamp)
        needed = _exact(request.cost)
        tokens = self._refilled(key, config, moment)
        allowed = needed <= tokens
        retry_after = _wait(config, tokens, needed)
        if allowed:
            tokens -= needed
        self._buckets[key] = (tokens, moment)
        return Decision(key, now, cost, allowed, _round_down(tokens), retry_after)

    def _refilled(self, key: str, config: BucketConfig, now: Fraction) -> Fraction:
        capacity = _exact(config.capacity)
        if key not in self._buckets:
            return capacity
        tokens, updated = self._buckets[key]
        if now < updated:
            raise TokenBucketError(f"timestamp for {key!r} must not go backwards")
        return min(capacity, tokens + (now - updated) * _exact(config.refill_rate))


def simulate(
    config: BucketConfig,
    requests: Iterable[Request | Mapping[str, object]],
    overrides: Mapping[str, BucketConfig] | None = None,
) -> tuple[Decision, ...]:
    """Run ``requests`` through fresh buckets and return their decisions.

    Records are :class:`Request` objects or mappings with ``key``,
    ``timestamp`` and optionally ``cost``.  All are validated before any is
    processed.  Decisions come in timestamp order; equal timestamps keep their
    input order.  Empty input gives an empty tuple.
    """
    limiter = TokenBucketLimiter(config, overrides)
    if isinstance(requests, (str, bytes, Mapping)) or not isinstance(requests, Iterable):
        raise TokenBucketError("requests must be an iterable of records")
    records = [_to_request(record) for record in requests]
    records.sort(key=lambda request: _exact(request.timestamp))
    return tuple(limiter.consume(r.key, r.timestamp, r.cost) for r in records)


def _to_request(record: object) -> Request:
    if isinstance(record, Request):
        return record
    if not isinstance(record, Mapping):
        raise TokenBucketError("each record must be a Request or a mapping")
    fields = set(record)
    if not _REQUIRED_FIELDS <= fields <= _ALLOWED_FIELDS:
        raise TokenBucketError(
            "a record needs 'key' and 'timestamp' and may only add 'cost'"
        )
    return Request(**record)


def _check_key(key: object) -> None:
    if not isinstance(key, str) or not key.strip():
        raise TokenBucketError("key must be a non-empty string")


def _check_number(name: str, value: object, minimum: float) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TokenBucketError(f"{name} must be an int or float")
    # NaN fails every comparison, so it is rejected here along with infinities.
    if not minimum <= value <= MAX_VALUE:
        raise TokenBucketError(f"{name} must be between {minimum} and {MAX_VALUE}")


def _exact(value: float) -> Fraction:
    if isinstance(value, float):
        return Fraction(float.__repr__(value))
    return Fraction(value)


def _round_down(value: Fraction) -> float:
    result = float(value)
    while _exact(result) > value:
        result = math.nextafter(result, -math.inf)
    return result


def _wait(config: BucketConfig, tokens: Fraction, cost: Fraction) -> float | None:
    if cost > _exact(config.capacity):
        return None
    wait = max(Fraction(0), (cost - tokens) / _exact(config.refill_rate))
    # Round up so that the estimate is never too short.
    result = float(wait)
    while _exact(result) < wait:
        result = math.nextafter(result, math.inf)
    return result
