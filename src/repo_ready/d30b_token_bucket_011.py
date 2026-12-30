"""Deterministic multi-key token bucket rate limiter (variant d30b-011).

Pure standard library.  Time is an injected integer number of milliseconds
(``now_ms``), never read from a clock, so every result is reproducible.

- :class:`BucketSpec` describes one bucket: ``capacity`` is the burst ceiling
  (maximum tokens held), and tokens refill at ``refill_tokens`` per
  ``refill_interval_ms`` milliseconds.
- :class:`TokenBucketLimiter` keeps one bucket per key.  A new key starts full.
  :meth:`TokenBucketLimiter.acquire` takes ``cost`` tokens when available and
  otherwise reports how long to wait; :meth:`TokenBucketLimiter.wait_time_ms`
  gives the same estimate without consuming tokens.
- :func:`specs_from_records` validates mapping records such as
  ``{"key": "api", "capacity": 10, "refill_tokens": 1, "refill_interval_ms": 100}``
  into a deterministic, key-sorted mapping of specs.

Token counts are exact :class:`fractions.Fraction` values, so refills
accumulate without rounding drift.  Wait times are rounded up to whole
milliseconds so that waiting the reported time always suffices.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction

__all__ = [
    "AcquireResult",
    "BucketSpec",
    "BucketState",
    "TokenBucketLimiter",
    "refill",
    "specs_from_records",
]

_RECORD_FIELDS = ("key", "capacity", "refill_tokens", "refill_interval_ms")


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _check_int(name: str, value: object, minimum: int) -> int:
    if not _is_int(value):
        raise TypeError(f"{name} must be an int, not {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _check_key(key: object) -> str:
    if not isinstance(key, str):
        raise TypeError(f"key must be a str, not {type(key).__name__}")
    if not key:
        raise ValueError("key must be a non-empty string")
    return key


@dataclass(frozen=True)
class BucketSpec:
    """Limits of one bucket.

    ``capacity`` is the burst ceiling (>= 1).  Tokens refill at
    ``refill_tokens`` (>= 1) per ``refill_interval_ms`` (>= 1).
    """

    capacity: int
    refill_tokens: int
    refill_interval_ms: int

    def __post_init__(self) -> None:
        _check_int("capacity", self.capacity, 1)
        _check_int("refill_tokens", self.refill_tokens, 1)
        _check_int("refill_interval_ms", self.refill_interval_ms, 1)


@dataclass(frozen=True)
class BucketState:
    """Token count of one key as of ``updated_at_ms``."""

    key: str
    tokens: Fraction
    updated_at_ms: int

    def __post_init__(self) -> None:
        _check_key(self.key)
        if not isinstance(self.tokens, Fraction):
            raise TypeError(
                f"tokens must be a Fraction, not {type(self.tokens).__name__}"
            )
        _check_int("updated_at_ms", self.updated_at_ms, 0)


@dataclass(frozen=True)
class AcquireResult:
    """Outcome of :meth:`TokenBucketLimiter.acquire`.

    ``retry_after_ms`` is 0 when allowed, otherwise the whole milliseconds to
    wait before ``cost`` tokens are available.
    """

    key: str
    allowed: bool
    cost: int
    remaining: Fraction
    retry_after_ms: int


def refill(state: BucketState, spec: BucketSpec, now_ms: int) -> BucketState:
    """Return ``state`` advanced to ``now_ms``, capped at the burst ceiling.

    Raises ``ValueError`` if ``now_ms`` is earlier than ``state.updated_at_ms``.
    """
    if not isinstance(state, BucketState):
        raise TypeError(f"state must be a BucketState, not {type(state).__name__}")
    if not isinstance(spec, BucketSpec):
        raise TypeError(f"spec must be a BucketSpec, not {type(spec).__name__}")
    _check_int("now_ms", now_ms, 0)
    if now_ms < state.updated_at_ms:
        raise ValueError(
            f"now_ms {now_ms} is earlier than last update {state.updated_at_ms}"
        )
    elapsed = now_ms - state.updated_at_ms
    added = Fraction(elapsed * spec.refill_tokens, spec.refill_interval_ms)
    tokens = min(Fraction(spec.capacity), state.tokens + added)
    return BucketState(key=state.key, tokens=tokens, updated_at_ms=now_ms)


def _wait_ms(deficit: Fraction, spec: BucketSpec) -> int:
    if deficit <= 0:
        return 0
    return math.ceil(deficit * spec.refill_interval_ms / spec.refill_tokens)


class TokenBucketLimiter:
    """Rate limiter with one token bucket per key.

    ``specs`` maps each allowed key to its :class:`BucketSpec`; keys not in
    the mapping raise ``KeyError``.  Each key's clock must not move backwards.
    """

    def __init__(self, specs: Mapping[str, BucketSpec]) -> None:
        if not isinstance(specs, Mapping):
            raise TypeError(f"specs must be a mapping, not {type(specs).__name__}")
        checked: dict[str, BucketSpec] = {}
        for key, spec in specs.items():
            _check_key(key)
            if not isinstance(spec, BucketSpec):
                raise TypeError(
                    f"spec for {key!r} must be a BucketSpec, not {type(spec).__name__}"
                )
            checked[key] = spec
        self._specs: dict[str, BucketSpec] = dict(sorted(checked.items()))
        self._states: dict[str, BucketState] = {}

    @property
    def keys(self) -> tuple[str, ...]:
        """Configured keys in sorted order."""
        return tuple(self._specs)

    def _spec(self, key: object) -> BucketSpec:
        _check_key(key)
        if key not in self._specs:
            raise KeyError(f"unknown key {key!r}")
        return self._specs[key]

    def _current(self, key: str, spec: BucketSpec, now_ms: int) -> BucketState:
        _check_int("now_ms", now_ms, 0)
        state = self._states.get(key)
        if state is None:
            state = BucketState(key=key, tokens=Fraction(spec.capacity), updated_at_ms=now_ms)
        return refill(state, spec, now_ms)

    def _check_cost(self, cost: object, spec: BucketSpec) -> int:
        _check_int("cost", cost, 1)
        if cost > spec.capacity:
            raise ValueError(
                f"cost {cost} exceeds burst capacity {spec.capacity}"
            )
        return cost

    def acquire(self, key: str, now_ms: int, cost: int = 1) -> AcquireResult:
        """Take ``cost`` tokens for ``key`` at ``now_ms`` if available."""
        spec = self._spec(key)
        self._check_cost(cost, spec)
        state = self._current(key, spec, now_ms)
        if state.tokens >= cost:
            state = BucketState(key, state.tokens - cost, state.updated_at_ms)
            allowed, retry = True, 0
        else:
            allowed = False
            retry = _wait_ms(cost - state.tokens, spec)
        self._states[key] = state
        return AcquireResult(
            key=key,
            allowed=allowed,
            cost=cost,
            remaining=state.tokens,
            retry_after_ms=retry,
        )

    def wait_time_ms(self, key: str, now_ms: int, cost: int = 1) -> int:
        """Milliseconds from ``now_ms`` until ``cost`` tokens are available.

        Does not consume tokens or change the stored state.
        """
        spec = self._spec(key)
        self._check_cost(cost, spec)
        state = self._current(key, spec, now_ms)
        return _wait_ms(cost - state.tokens, spec)

    def snapshot(self) -> tuple[BucketState, ...]:
        """States of every key that has been touched, sorted by key."""
        return tuple(self._states[key] for key in sorted(self._states))


def specs_from_records(records: Iterable[Mapping[str, object]]) -> dict[str, BucketSpec]:
    """Validate records into ``{key: BucketSpec}``, sorted by key.

    Each record must be a mapping with exactly the fields ``key``,
    ``capacity``, ``refill_tokens`` and ``refill_interval_ms``.  Duplicate
    keys are rejected.
    """
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise TypeError(f"records must be an iterable of mappings, not {type(records).__name__}")
    result: dict[str, BucketSpec] = {}
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(
                f"record {index} must be a mapping, not {type(record).__name__}"
            )
        missing = [f for f in _RECORD_FIELDS if f not in record]
        if missing:
            raise ValueError(f"record {index} is missing fields: {', '.join(missing)}")
        extra = sorted(str(f) for f in record if f not in _RECORD_FIELDS)
        if extra:
            raise ValueError(f"record {index} has unknown fields: {', '.join(extra)}")
        key = _check_key(record["key"])
        if key in result:
            raise ValueError(f"duplicate key {key!r} in record {index}")
        result[key] = BucketSpec(
            capacity=record["capacity"],  # type: ignore[arg-type]
            refill_tokens=record["refill_tokens"],  # type: ignore[arg-type]
            refill_interval_ms=record["refill_interval_ms"],  # type: ignore[arg-type]
        )
    return dict(sorted(result.items()))
