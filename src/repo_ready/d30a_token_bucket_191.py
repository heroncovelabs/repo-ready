"""Deterministic multi-key token bucket rate limiter (variant d30a-191).

Pure standard library.  No clock is read: every operation takes the current
time in seconds, so the same calls always give the same results.

Each key owns a bucket that starts full, holds at most ``capacity`` tokens
(the burst ceiling) and gains ``refill_rate`` tokens per second.  A request is
allowed when its bucket holds at least ``cost`` tokens; a denied request takes
nothing.  Arithmetic is exact (:class:`fractions.Fraction`, reading floats as
their shortest decimal form), so repeated refills do not drift.

Inputs are ``int`` or ``float`` (not ``bool``) and finite.  Capacity, refill
rate and cost must be positive; times must be zero or more and must not move
backwards for a key.  Anything else raises :class:`TokenBucketError`.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction

__all__ = [
    "BucketConfig",
    "Decision",
    "TokenBucketError",
    "TokenBucketLimiter",
]

_REQUIRED_FIELDS = frozenset({"key", "at"})
_RECORD_FIELDS = _REQUIRED_FIELDS | {"cost"}


class TokenBucketError(ValueError):
    """Raised for invalid configuration, arguments or request records."""


def _exact(value: int | float) -> Fraction:
    if isinstance(value, float):
        return Fraction(float.__repr__(value))
    return Fraction(value)


def _number(value: object, field: str, *, positive: bool) -> Fraction:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TokenBucketError(f"{field} must be an int or float, got {type(value).__name__}")
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite:
        raise TokenBucketError(f"{field} must be finite")
    if value < 0 or (positive and value == 0):
        bound = "greater than zero" if positive else "zero or more"
        raise TokenBucketError(f"{field} must be {bound}, got {value!r}")
    return _exact(value)


def _key(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise TokenBucketError(f"key must be a non-blank string, got {value!r}")
    return value


def _float_down(value: Fraction) -> float:
    """Largest float that does not overstate ``value``."""
    result = float(value)
    while _exact(result) > value:
        result = math.nextafter(result, -math.inf)
    return result


def _float_up(value: Fraction) -> float:
    """Smallest float that does not understate ``value``; may be ``inf``."""
    try:
        result = float(value)
    except OverflowError:
        return math.inf
    while math.isfinite(result) and _exact(result) < value:
        result = math.nextafter(result, math.inf)
    return result


@dataclass(frozen=True)
class BucketConfig:
    """Burst ceiling and refill speed (tokens per second) of a bucket."""

    capacity: int | float
    refill_rate: int | float

    def __post_init__(self) -> None:
        _number(self.capacity, "capacity", positive=True)
        _number(self.refill_rate, "refill_rate", positive=True)


@dataclass(frozen=True)
class Decision:
    """Outcome of one request, or of a preview of it.

    ``remaining`` is the tokens left afterwards, rounded down.  ``wait_seconds``
    is ``0.0`` when allowed, the time until the bucket holds ``cost`` tokens
    (rounded up) when denied, and ``None`` when ``cost`` exceeds the capacity
    and so can never be allowed.
    """

    key: str
    at: int | float
    cost: int | float
    allowed: bool
    remaining: float
    wait_seconds: float | None


class TokenBucketLimiter:
    """Independent token buckets for any number of keys.

    Keys listed in ``overrides`` use their own config; all others use
    ``default``.  Not thread-safe.
    """

    def __init__(
        self,
        default: BucketConfig,
        overrides: Mapping[str, BucketConfig] | None = None,
    ) -> None:
        if not isinstance(default, BucketConfig):
            raise TokenBucketError("default must be a BucketConfig")
        if overrides is not None and not isinstance(overrides, Mapping):
            raise TokenBucketError("overrides must be a mapping")
        self._default = default
        self._overrides = dict(overrides or {})
        for key, config in self._overrides.items():
            _key(key)
            if not isinstance(config, BucketConfig):
                raise TokenBucketError(f"override for {key!r} must be a BucketConfig")
        # key -> (tokens, time of that token count)
        self._state: dict[str, tuple[Fraction, Fraction]] = {}

    def keys(self) -> list[str]:
        """Return the keys that have made a request, sorted."""
        return sorted(self._state)

    def acquire(self, key: str, *, at: int | float, cost: int | float = 1) -> Decision:
        """Take ``cost`` tokens from ``key``'s bucket at time ``at`` if it holds them."""
        decision, state = self._evaluate(key, at, cost)
        self._state[key] = state
        return decision

    def peek(self, key: str, *, at: int | float, cost: int | float = 1) -> Decision:
        """Return what :meth:`acquire` would decide, without changing anything."""
        return self._evaluate(key, at, cost)[0]

    def process(self, records: Iterable[Mapping[str, object]]) -> list[Decision]:
        """Apply a batch of request records and return their decisions.

        A record is a mapping with ``key``, ``at`` and optionally ``cost``
        (default 1); other fields are errors.  Records are applied, and their
        decisions returned, in ``(at, key, cost)`` order whatever the input
        order.  The whole batch is validated first: if any record is invalid,
        no bucket changes.
        """
        if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
            raise TokenBucketError("records must be an iterable of mappings")
        batch = [self._record(index, record) for index, record in enumerate(records)]
        batch.sort(key=lambda r: (_exact(r[1]), r[0], _exact(r[2])))
        return [self.acquire(key, at=at, cost=cost) for key, at, cost in batch]

    def _record(self, index: int, record: object) -> tuple[str, int | float, int | float]:
        if not isinstance(record, Mapping):
            raise TokenBucketError(f"record {index} must be a mapping")
        missing = _REQUIRED_FIELDS - record.keys()
        unknown = record.keys() - _RECORD_FIELDS
        if missing:
            raise TokenBucketError(f"record {index} is missing {sorted(missing)}")
        if unknown:
            raise TokenBucketError(f"record {index} has unknown fields {sorted(map(repr, unknown))}")
        key, at, cost = record["key"], record["at"], record.get("cost", 1)
        try:
            self._evaluate(key, at, cost)
        except TokenBucketError as error:
            raise TokenBucketError(f"record {index}: {error}") from None
        return key, at, cost

    def _evaluate(
        self, key: str, at: int | float, cost: int | float
    ) -> tuple[Decision, tuple[Fraction, Fraction]]:
        _key(key)
        now = _number(at, "at", positive=False)
        needed = _number(cost, "cost", positive=True)
        config = self._overrides.get(key, self._default)
        capacity = _exact(config.capacity)
        rate = _exact(config.refill_rate)

        tokens, since = self._state.get(key, (capacity, now))
        if now < since:
            raise TokenBucketError(f"at must not move backwards for key {key!r}, got {at!r}")
        tokens = min(capacity, tokens + (now - since) * rate)

        allowed = needed <= tokens
        wait: float | None = 0.0
        if allowed:
            tokens -= needed
        elif needed > capacity:
            wait = None
        else:
            wait = _float_up((needed - tokens) / rate)
        decision = Decision(key, at, cost, allowed, _float_down(tokens), wait)
        return decision, (tokens, now)
