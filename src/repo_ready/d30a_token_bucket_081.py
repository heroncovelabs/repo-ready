"""Deterministic multi-key token bucket rate limiter (variant d30a-081).

The limiter keeps one token bucket per key.  Every bucket shares a
:class:`BucketSpec` that defines the burst ceiling (``capacity``) and the refill
schedule (``refill_tokens`` tokens every ``refill_interval_ms`` milliseconds).

All arithmetic is integer arithmetic on caller-supplied millisecond clocks, so
identical call sequences always produce identical results.  Refill is applied
in whole intervals only: the bucket's ``last_refill_ms`` advances by whole
intervals, which means partial intervals are never lost or double counted.
Once a bucket is full its clock is reset to the current time.

The clock must be monotonic: a limiter rejects any ``now_ms`` earlier than a
time it has already seen.  Only the standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

__all__ = [
    "MAX_INT",
    "AcquireResult",
    "BucketSpec",
    "BucketState",
    "MultiKeyTokenBucket",
    "refill",
    "wait_time_ms",
]

MAX_INT = 2**63 - 1


def _check_int(name: str, value: object, minimum: int) -> int:
    """Return ``value`` if it is a plain int in ``[minimum, MAX_INT]``."""
    if type(value) is not int:
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum or value > MAX_INT:
        raise ValueError(f"{name} must be between {minimum} and {MAX_INT}, got {value}")
    return value


@dataclass(frozen=True)
class BucketSpec:
    """Shared configuration for every bucket of a limiter.

    ``capacity`` is the burst ceiling: the maximum number of tokens a bucket can
    hold.  ``refill_tokens`` tokens are added for each full
    ``refill_interval_ms`` that elapses.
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
    """Token count of one bucket and the time up to which refill was applied."""

    tokens: int
    last_refill_ms: int

    def __post_init__(self) -> None:
        _check_int("tokens", self.tokens, 0)
        _check_int("last_refill_ms", self.last_refill_ms, 0)


@dataclass(frozen=True)
class AcquireResult:
    """Outcome of :meth:`MultiKeyTokenBucket.try_acquire`.

    ``retry_after_ms`` is 0 when the request was allowed, otherwise the number
    of milliseconds until enough tokens will be available.
    """

    key: str
    allowed: bool
    cost: int
    tokens_remaining: int
    retry_after_ms: int


def _check_key(key: object) -> str:
    if type(key) is not str:
        raise TypeError(f"key must be a str, got {type(key).__name__}")
    if key == "":
        raise ValueError("key must be a non-empty string")
    return key


def _check_cost(cost: object, capacity: int) -> int:
    value = _check_int("cost", cost, 1)
    if value > capacity:
        raise ValueError(f"cost {value} exceeds bucket capacity {capacity}")
    return value


def _check_spec(spec: object) -> BucketSpec:
    if not isinstance(spec, BucketSpec):
        raise TypeError(f"spec must be a BucketSpec, got {type(spec).__name__}")
    return spec


def _check_state(state: object) -> BucketState:
    if not isinstance(state, BucketState):
        raise TypeError(f"state must be a BucketState, got {type(state).__name__}")
    return state


def refill(state: BucketState, spec: BucketSpec, now_ms: int) -> BucketState:
    """Return ``state`` brought up to ``now_ms`` according to ``spec``.

    Only whole refill intervals since ``state.last_refill_ms`` are credited.
    The token count never exceeds ``spec.capacity``.  ``now_ms`` must not be
    earlier than ``state.last_refill_ms``.
    """
    _check_state(state)
    _check_spec(spec)
    _check_int("now_ms", now_ms, 0)
    if now_ms < state.last_refill_ms:
        raise ValueError(
            f"now_ms {now_ms} is earlier than last_refill_ms {state.last_refill_ms}"
        )
    if state.tokens >= spec.capacity:
        return BucketState(tokens=spec.capacity, last_refill_ms=now_ms)
    intervals = (now_ms - state.last_refill_ms) // spec.refill_interval_ms
    if intervals == 0:
        return state
    added = intervals * spec.refill_tokens
    if state.tokens + added >= spec.capacity:
        return BucketState(tokens=spec.capacity, last_refill_ms=now_ms)
    return BucketState(
        tokens=state.tokens + added,
        last_refill_ms=state.last_refill_ms + intervals * spec.refill_interval_ms,
    )


def wait_time_ms(state: BucketState, spec: BucketSpec, now_ms: int, cost: int = 1) -> int:
    """Milliseconds from ``now_ms`` until ``cost`` tokens can be taken.

    Returns 0 when the bucket already holds enough tokens.  The estimate is
    exact for this schedule: it is the time at which the required number of
    whole refill intervals has completed.
    """
    _check_spec(spec)
    current = refill(state, spec, now_ms)
    needed_tokens = _check_cost(cost, spec.capacity)
    if current.tokens >= needed_tokens:
        return 0
    missing = needed_tokens - current.tokens
    intervals_needed = -(-missing // spec.refill_tokens)
    ready_at = current.last_refill_ms + intervals_needed * spec.refill_interval_ms
    return ready_at - now_ms


class MultiKeyTokenBucket:
    """Rate limiter holding one token bucket per key, all sharing one spec.

    Buckets start full.  Keys are created lazily on first use.  The limiter's
    clock is monotonic across all keys: every ``now_ms`` must be at least as
    large as the largest value seen so far.
    """

    def __init__(self, spec: BucketSpec, start_ms: int = 0) -> None:
        self._spec = _check_spec(spec)
        _check_int("start_ms", start_ms, 0)
        self._clock = start_ms
        self._buckets: dict[str, BucketState] = {}

    @property
    def spec(self) -> BucketSpec:
        return self._spec

    @property
    def clock_ms(self) -> int:
        return self._clock

    def _advance(self, now_ms: object) -> int:
        _check_int("now_ms", now_ms, 0)
        if now_ms < self._clock:
            raise ValueError(f"now_ms {now_ms} moves the clock back from {self._clock}")
        self._clock = now_ms
        return now_ms

    def _bucket(self, key: str, now_ms: int) -> BucketState:
        state = self._buckets.get(key)
        if state is None:
            state = BucketState(tokens=self._spec.capacity, last_refill_ms=now_ms)
        return refill(state, self._spec, now_ms)

    def try_acquire(self, key: object, now_ms: int, cost: int = 1) -> AcquireResult:
        """Take ``cost`` tokens from ``key`` if available at ``now_ms``.

        A denied request takes nothing and reports how long to wait.
        """
        name = _check_key(key)
        cost_value = _check_cost(cost, self._spec.capacity)
        now = self._advance(now_ms)
        state = self._bucket(name, now)
        if state.tokens >= cost_value:
            state = BucketState(tokens=state.tokens - cost_value, last_refill_ms=state.last_refill_ms)
            self._buckets[name] = state
            return AcquireResult(name, True, cost_value, state.tokens, 0)
        self._buckets[name] = state
        wait = wait_time_ms(state, self._spec, now, cost_value)
        return AcquireResult(name, False, cost_value, state.tokens, wait)

    def available(self, key: object, now_ms: int) -> int:
        """Tokens ``key`` holds at ``now_ms`` (advances the clock)."""
        name = _check_key(key)
        now = self._advance(now_ms)
        state = self._bucket(name, now)
        self._buckets[name] = state
        return state.tokens

    def wait_time(self, key: object, now_ms: int, cost: int = 1) -> int:
        """Milliseconds until ``cost`` tokens are available for ``key``."""
        name = _check_key(key)
        cost_value = _check_cost(cost, self._spec.capacity)
        now = self._advance(now_ms)
        state = self._bucket(name, now)
        self._buckets[name] = state
        return wait_time_ms(state, self._spec, now, cost_value)

    def snapshot(self) -> tuple[tuple[str, BucketState], ...]:
        """All known buckets as ``(key, state)`` pairs sorted by key."""
        return tuple((k, self._buckets[k]) for k in sorted(self._buckets))

    def load(self, records: Iterable[tuple[str, BucketState]]) -> None:
        """Replace all bucket states with validated ``(key, state)`` records.

        Each record must be a 2-tuple of ``str`` key and :class:`BucketState`.
        Duplicate keys and malformed records are rejected, and the limiter is
        left unchanged when validation fails.
        """
        if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
            raise TypeError("records must be an iterable of (key, BucketState) pairs")
        loaded: dict[str, BucketState] = {}
        for index, record in enumerate(records):
            if type(record) is not tuple or len(record) != 2:
                raise TypeError(f"record {index} must be a (key, BucketState) 2-tuple")
            name = _check_key(record[0])
            if name in loaded:
                raise ValueError(f"duplicate key {name!r} in record {index}")
            state = _check_state(record[1])
            if state.tokens > self._spec.capacity:
                raise ValueError(f"record {index} holds more tokens than capacity")
            if state.last_refill_ms > self._clock:
                raise ValueError(f"record {index} is later than the limiter clock")
            loaded[name] = state
        self._buckets = loaded
