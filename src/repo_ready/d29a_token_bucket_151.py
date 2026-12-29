"""Deterministic multi-key token bucket rate limiter with burst ceilings.

Pure standard library.  Time is injected by the caller as a plain number of
seconds (``now``), so nothing reads the wall clock and every result is
reproducible.

- :class:`BucketSpec` describes one bucket: ``capacity`` is the burst ceiling
  in tokens and ``refill_rate`` is the number of tokens added per second.
- :class:`MultiKeyTokenBucket` keeps an independent bucket per key.  A new key
  starts full.  Tokens refill linearly and never exceed ``capacity``.
- :func:`estimate_wait` returns the seconds until a cost becomes available.
- :func:`simulate_requests` replays request records ``{"key", "at", "cost"?}``
  in deterministic order ``(at, key, input position)`` and returns one result
  per record, in input order.

Every public entry point validates its inputs and raises ``TypeError`` for
wrong types and ``ValueError`` for out-of-range or malformed values.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "AcquireResult",
    "BucketSpec",
    "MultiKeyTokenBucket",
    "estimate_wait",
    "refill_tokens",
    "simulate_requests",
]

_RECORD_FIELDS = frozenset({"key", "at", "cost"})


def _finite(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def _key(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"key must be a string, got {type(value).__name__}")
    if not value.strip():
        raise ValueError("key must be a non-empty string")
    return value


def _cost(value: object, spec: BucketSpec) -> float:
    cost = _finite("cost", value)
    if cost <= 0:
        raise ValueError(f"cost must be positive, got {value!r}")
    if cost > spec.capacity:
        raise ValueError(
            f"cost {value!r} exceeds burst capacity {spec.capacity!r}"
        )
    return cost


@dataclass(frozen=True)
class BucketSpec:
    """Burst ceiling (``capacity``, tokens) and refill speed (``refill_rate``, tokens/second)."""

    capacity: float
    refill_rate: float

    def __post_init__(self) -> None:
        capacity = _finite("capacity", self.capacity)
        refill_rate = _finite("refill_rate", self.refill_rate)
        if capacity <= 0:
            raise ValueError(f"capacity must be positive, got {self.capacity!r}")
        if refill_rate <= 0:
            raise ValueError(f"refill_rate must be positive, got {self.refill_rate!r}")
        object.__setattr__(self, "capacity", capacity)
        object.__setattr__(self, "refill_rate", refill_rate)


@dataclass(frozen=True)
class AcquireResult:
    """Outcome of one acquire attempt.

    ``retry_after`` is ``0.0`` when allowed, otherwise the seconds to wait
    before the same cost could be taken.  ``tokens_after`` is the balance
    at ``now`` after the attempt.
    """

    key: str
    allowed: bool
    tokens_after: float
    retry_after: float


def refill_tokens(tokens: float, elapsed: float, spec: BucketSpec) -> float:
    """Return the token balance after ``elapsed`` seconds, capped at the burst ceiling."""
    if not isinstance(spec, BucketSpec):
        raise TypeError(f"spec must be a BucketSpec, got {type(spec).__name__}")
    balance = _finite("tokens", tokens)
    if balance < 0 or balance > spec.capacity:
        raise ValueError(f"tokens must be within [0, {spec.capacity!r}], got {tokens!r}")
    span = _finite("elapsed", elapsed)
    if span < 0:
        raise ValueError(f"elapsed must not be negative, got {elapsed!r}")
    return min(spec.capacity, balance + span * spec.refill_rate)


def estimate_wait(tokens: float, cost: float, spec: BucketSpec) -> float:
    """Return seconds until ``cost`` tokens are available from a balance of ``tokens``."""
    if not isinstance(spec, BucketSpec):
        raise TypeError(f"spec must be a BucketSpec, got {type(spec).__name__}")
    balance = _finite("tokens", tokens)
    if balance < 0 or balance > spec.capacity:
        raise ValueError(f"tokens must be within [0, {spec.capacity!r}], got {tokens!r}")
    needed = _cost(cost, spec)
    if balance >= needed:
        return 0.0
    return (needed - balance) / spec.refill_rate


class MultiKeyTokenBucket:
    """Independent token buckets keyed by string, sharing one :class:`BucketSpec`."""

    def __init__(self, spec: BucketSpec) -> None:
        if not isinstance(spec, BucketSpec):
            raise TypeError(f"spec must be a BucketSpec, got {type(spec).__name__}")
        self._spec = spec
        # key -> (token balance, time of last update)
        self._state: dict[str, tuple[float, float]] = {}

    @property
    def spec(self) -> BucketSpec:
        return self._spec

    def keys(self) -> tuple[str, ...]:
        """Return the keys that have been acquired, sorted."""
        return tuple(sorted(self._state))

    def available(self, key: str, now: float) -> float:
        """Return the token balance for ``key`` at ``now`` without consuming anything."""
        return self._tokens_at(_key(key), _finite("now", now))

    def wait_time(self, key: str, now: float, cost: float = 1.0) -> float:
        """Return seconds until ``cost`` tokens are available for ``key`` at ``now``."""
        name = _key(key)
        moment = _finite("now", now)
        needed = _cost(cost, self._spec)
        return estimate_wait(self._tokens_at(name, moment), needed, self._spec)

    def try_acquire(self, key: str, now: float, cost: float = 1.0) -> AcquireResult:
        """Consume ``cost`` tokens for ``key`` if available, otherwise report the wait."""
        name = _key(key)
        moment = _finite("now", now)
        needed = _cost(cost, self._spec)
        tokens = self._tokens_at(name, moment)
        if tokens >= needed:
            tokens -= needed
            result = AcquireResult(name, True, tokens, 0.0)
        else:
            wait = estimate_wait(tokens, needed, self._spec)
            result = AcquireResult(name, False, tokens, wait)
        self._state[name] = (tokens, moment)
        return result

    def _tokens_at(self, key: str, now: float) -> float:
        if key not in self._state:
            return self._spec.capacity
        tokens, updated = self._state[key]
        if now < updated:
            raise ValueError(
                f"now must not be before {updated!r} for key {key!r}, got {now!r}"
            )
        return refill_tokens(tokens, now - updated, self._spec)


def _parse_record(index: int, record: object) -> tuple[str, float, float]:
    if not isinstance(record, Mapping):
        raise TypeError(f"record {index} must be a mapping, got {type(record).__name__}")
    unknown = set(record) - _RECORD_FIELDS
    if unknown:
        raise ValueError(f"record {index} has unknown fields: {sorted(map(str, unknown))}")
    for required in ("key", "at"):
        if required not in record:
            raise ValueError(f"record {index} is missing {required!r}")
    key = _key(record["key"])
    at = _finite(f"record {index} at", record["at"])
    cost = _finite(f"record {index} cost", record.get("cost", 1.0))
    return key, at, cost


def simulate_requests(
    spec: BucketSpec, records: Iterable[Mapping[str, object]]
) -> tuple[AcquireResult, ...]:
    """Replay request records against a fresh limiter and return one result per record.

    Records are processed in ``(at, key, input position)`` order so the outcome
    does not depend on how the caller ordered them.  Results are returned in
    input order.  Each record is a mapping with ``key`` and ``at`` (seconds) and
    an optional positive ``cost`` (default ``1.0``).
    """
    if not isinstance(spec, BucketSpec):
        raise TypeError(f"spec must be a BucketSpec, got {type(spec).__name__}")
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise TypeError("records must be an iterable of mappings")
    parsed = [_parse_record(index, record) for index, record in enumerate(records)]
    order = sorted(range(len(parsed)), key=lambda i: (parsed[i][1], parsed[i][0], i))
    limiter = MultiKeyTokenBucket(spec)
    results: list[AcquireResult | None] = [None] * len(parsed)
    for index in order:
        key, at, cost = parsed[index]
        results[index] = limiter.try_acquire(key, at, cost)
    return tuple(result for result in results if result is not None)
