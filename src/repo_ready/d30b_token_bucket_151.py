"""Deterministic multi-key token bucket rate limiter (variant d30b-151).

Pure standard library.  Each key owns an independent bucket that holds at
most ``capacity`` tokens (the burst ceiling) and refills continuously at
``refill_rate`` tokens per second.  Time is injected by the caller as a
finite, non-negative number of seconds, so no clock is read and every result
is reproducible.

- :class:`TokenBucketConfig` describes one bucket shape.
- :class:`MultiKeyTokenBucket` tracks one bucket per key.
  :meth:`~MultiKeyTokenBucket.try_acquire` consumes tokens when enough are
  available; :meth:`~MultiKeyTokenBucket.wait_time` estimates how long until
  they will be.
- :meth:`~MultiKeyTokenBucket.acquire_batch` applies a sequence of request
  records in order.  All records are validated before any state changes, so a
  malformed record leaves the limiter untouched.

Refill math: ``tokens(t) = min(capacity, tokens_at_last_update + (t - last) *
refill_rate)``.  A request of ``cost`` tokens is allowed when ``tokens(t) >=
cost``; otherwise nothing is consumed and the wait is ``(cost - tokens(t)) /
refill_rate`` seconds.

Invalid arguments raise :class:`TypeError` when the type is wrong and
:class:`ValueError` when the value is out of range.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

__all__ = [
    "MAX_CAPACITY",
    "AcquireResult",
    "BatchRecord",
    "MultiKeyTokenBucket",
    "TokenBucketConfig",
]

# Largest capacity accepted; every value up to it is exactly representable as
# a float, so token arithmetic stays exact for integral amounts.
MAX_CAPACITY = 2**53

_RECORD_FIELDS = frozenset({"key", "now", "cost"})


def _check_key(key: object) -> str:
    if not isinstance(key, str):
        raise TypeError(f"key must be a str, not {type(key).__name__}")
    if not key:
        raise ValueError("key must be a non-empty string")
    return key


def _check_int(name: str, value: object, minimum: int, maximum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, not {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be <= {maximum}, got {value}")
    return value


def _check_real(name: str, value: object) -> float:
    """Return ``value`` as a finite float, rejecting bools and non-numbers."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, not {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} is too large to be finite") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {number}")
    return number


@dataclass(frozen=True)
class TokenBucketConfig:
    """Shape of a token bucket.

    ``capacity`` is the burst ceiling in tokens (an int from 1 to
    :data:`MAX_CAPACITY`).  ``refill_rate`` is tokens added per second (a
    finite number greater than zero); it is stored as a float.
    """

    capacity: int
    refill_rate: float

    def __post_init__(self) -> None:
        _check_int("capacity", self.capacity, 1, MAX_CAPACITY)
        rate = _check_real("refill_rate", self.refill_rate)
        if rate <= 0:
            raise ValueError(f"refill_rate must be > 0, got {rate}")
        object.__setattr__(self, "refill_rate", rate)


@dataclass(frozen=True)
class AcquireResult:
    """Outcome of one acquire attempt.

    ``tokens_remaining`` is the level after the attempt.  ``wait_seconds`` is
    0.0 when allowed, otherwise the estimated time until the request would be
    allowed.
    """

    key: str
    allowed: bool
    tokens_remaining: float
    wait_seconds: float


@dataclass(frozen=True)
class BatchRecord:
    """One validated request for :meth:`MultiKeyTokenBucket.acquire_batch`."""

    key: str
    now: float
    cost: int = 1


@dataclass
class _BucketState:
    tokens: float
    updated_at: float


@dataclass
class MultiKeyTokenBucket:
    """Independent token buckets, one per key, sharing one :class:`TokenBucketConfig`.

    Buckets start full.  Keys are created on first use.  Each key must be
    used with non-decreasing ``now`` values.
    """

    config: TokenBucketConfig
    _states: dict[str, _BucketState] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.config, TokenBucketConfig):
            raise TypeError(
                f"config must be a TokenBucketConfig, not {type(self.config).__name__}"
            )

    def keys(self) -> list[str]:
        """Return the keys seen so far, sorted."""
        return sorted(self._states)

    def available(self, key: str, now: float) -> float:
        """Return the tokens available for ``key`` at time ``now`` (no state change)."""
        _check_key(key)
        at = _check_real("now", now)
        if at < 0:
            raise ValueError(f"now must be >= 0, got {at}")
        return self._project(self._states.get(key), at)

    def wait_time(self, key: str, now: float, cost: int = 1) -> float:
        """Return seconds until ``cost`` tokens are available for ``key`` (no state change)."""
        _check_key(key)
        at = _check_real("now", now)
        if at < 0:
            raise ValueError(f"now must be >= 0, got {at}")
        cost = _check_int("cost", cost, 1, self.config.capacity)
        tokens = self._project(self._states.get(key), at)
        return self._wait(tokens, cost)

    def try_acquire(self, key: str, now: float, cost: int = 1) -> AcquireResult:
        """Consume ``cost`` tokens for ``key`` at time ``now`` if available."""
        _check_key(key)
        at = _check_real("now", now)
        if at < 0:
            raise ValueError(f"now must be >= 0, got {at}")
        cost = _check_int("cost", cost, 1, self.config.capacity)
        state = self._states.get(key)
        if state is not None and at < state.updated_at:
            raise ValueError(
                f"now must not go backwards for key {key!r}: {at} < {state.updated_at}"
            )
        result, new_state = self._apply(key, state, at, cost)
        self._states[key] = new_state
        return result

    def acquire_batch(self, records: Iterable[Mapping[str, object]]) -> list[AcquireResult]:
        """Apply request records in order and return one result per record.

        Each record is a mapping with ``key`` and ``now`` and an optional
        ``cost`` (default 1).  Every record is validated first; if any is
        malformed, or a key's time goes backwards, nothing is applied.  An
        empty iterable returns an empty list.
        """
        if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
            raise TypeError(
                f"records must be an iterable of mappings, not {type(records).__name__}"
            )
        parsed = [self._parse_record(index, record) for index, record in enumerate(records)]

        working: dict[str, _BucketState] = {}
        results: list[AcquireResult] = []
        for rec in parsed:
            state = working.get(rec.key, self._states.get(rec.key))
            if state is not None and rec.now < state.updated_at:
                raise ValueError(
                    f"now must not go backwards for key {rec.key!r}: "
                    f"{rec.now} < {state.updated_at}"
                )
            result, new_state = self._apply(rec.key, state, rec.now, rec.cost)
            working[rec.key] = new_state
            results.append(result)
        self._states.update(working)
        return results

    def _parse_record(self, index: int, record: object) -> BatchRecord:
        if not isinstance(record, Mapping):
            raise TypeError(
                f"record {index} must be a mapping, not {type(record).__name__}"
            )
        unknown = set(record) - _RECORD_FIELDS
        if unknown:
            raise ValueError(f"record {index} has unknown fields: {sorted(map(str, unknown))}")
        for required in ("key", "now"):
            if required not in record:
                raise ValueError(f"record {index} is missing {required!r}")
        try:
            key = _check_key(record["key"])
            now = _check_real("now", record["now"])
            if now < 0:
                raise ValueError(f"now must be >= 0, got {now}")
            cost = _check_int("cost", record.get("cost", 1), 1, self.config.capacity)
        except (TypeError, ValueError) as exc:
            raise type(exc)(f"record {index}: {exc}") from exc
        return BatchRecord(key=key, now=now, cost=cost)

    def _project(self, state: _BucketState | None, at: float) -> float:
        if state is None:
            return float(self.config.capacity)
        if at < state.updated_at:
            raise ValueError(f"now must not go backwards: {at} < {state.updated_at}")
        elapsed = at - state.updated_at
        return min(
            float(self.config.capacity),
            state.tokens + elapsed * self.config.refill_rate,
        )

    def _wait(self, tokens: float, cost: int) -> float:
        if tokens >= cost:
            return 0.0
        return (cost - tokens) / self.config.refill_rate

    def _apply(
        self, key: str, state: _BucketState | None, at: float, cost: int
    ) -> tuple[AcquireResult, _BucketState]:
        tokens = self._project(state, at)
        if tokens >= cost:
            tokens -= cost
            wait = 0.0
            allowed = True
        else:
            wait = self._wait(tokens, cost)
            allowed = False
        return (
            AcquireResult(
                key=key,
                allowed=allowed,
                tokens_remaining=tokens,
                wait_seconds=wait,
            ),
            _BucketState(tokens=tokens, updated_at=at),
        )
