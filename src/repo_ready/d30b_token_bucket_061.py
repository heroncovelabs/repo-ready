"""Deterministic multi-key token bucket rate limiter (variant d30b-061).

Time is supplied by the caller as integer ticks (for example milliseconds),
so no wall clock is read and identical call sequences always produce identical
results.  Token amounts and refill rates are exact :class:`fractions.Fraction`
values, so refill math never suffers from floating-point drift.

Each bucket holds at most ``capacity`` tokens; that ceiling is also the burst
limit, because a bucket that has been idle can only ever spend ``capacity``
tokens at once.  Tokens accrue at ``refill_rate`` tokens per tick.

Only the standard library is used.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Tuple, Union

__all__ = [
    "AcquireResult",
    "BucketSpec",
    "BucketSnapshot",
    "MultiAcquireResult",
    "MultiKeyTokenBucket",
    "refill_tokens",
    "wait_ticks_for",
]

Number = Union[int, Fraction]

_KEY_RE = re.compile(r"[^\x00-\x1f\x7f]+")


def _check_key(value: object, name: str = "key") -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")
    if not _KEY_RE.fullmatch(value):
        raise ValueError(f"{name} must be non-empty and free of control characters")
    return value


def _check_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    return value


def _check_tick(value: object, name: str = "now") -> int:
    v = _check_int(value, name)
    if v < 0:
        raise ValueError(f"{name} must be >= 0, got {v}")
    return v


def _check_rate(value: object) -> Fraction:
    if isinstance(value, bool) or not isinstance(value, (int, Fraction)):
        raise TypeError(
            f"refill_rate must be an int or Fraction, got {type(value).__name__}"
        )
    rate = Fraction(value)
    if rate <= 0:
        raise ValueError(f"refill_rate must be > 0, got {rate}")
    return rate


def _check_cost(value: object, capacity: Optional[int] = None) -> int:
    cost = _check_int(value, "cost")
    if cost < 1:
        raise ValueError(f"cost must be >= 1, got {cost}")
    if capacity is not None and cost > capacity:
        raise ValueError(f"cost {cost} exceeds bucket capacity {capacity}")
    return cost


@dataclass(frozen=True)
class BucketSpec:
    """Configuration of one bucket.

    ``capacity`` is the burst ceiling (maximum tokens ever stored);
    ``refill_rate`` is tokens added per tick and must be positive.
    """

    key: str
    capacity: int
    refill_rate: Fraction

    def __post_init__(self) -> None:
        _check_key(self.key)
        capacity = _check_int(self.capacity, "capacity")
        if capacity < 1:
            raise ValueError(f"capacity must be >= 1, got {capacity}")
        object.__setattr__(self, "capacity", capacity)
        object.__setattr__(self, "refill_rate", _check_rate(self.refill_rate))


@dataclass(frozen=True)
class BucketSnapshot:
    """Token level of one bucket at a given tick."""

    key: str
    tokens: Fraction
    capacity: int


@dataclass(frozen=True)
class AcquireResult:
    """Outcome of a single-key acquire.

    ``wait_ticks`` is 0 when allowed, otherwise the estimated number of ticks
    until the same request would be allowed.
    """

    key: str
    allowed: bool
    remaining: Fraction
    wait_ticks: int


@dataclass(frozen=True)
class MultiAcquireResult:
    """Outcome of an atomic multi-key acquire.

    Results are ordered by key.  When ``allowed`` is False no bucket changed
    and ``wait_ticks`` is the longest wait among the requested keys.
    """

    allowed: bool
    results: Tuple[AcquireResult, ...]
    wait_ticks: int


def refill_tokens(
    tokens: Number, elapsed: int, refill_rate: Number, capacity: int
) -> Fraction:
    """Return tokens after ``elapsed`` ticks of refill, capped at ``capacity``."""
    tok = Fraction(_check_number(tokens, "tokens"))
    el = _check_tick(elapsed, "elapsed")
    rate = _check_rate(refill_rate)
    cap = _check_int(capacity, "capacity")
    if cap < 1:
        raise ValueError(f"capacity must be >= 1, got {cap}")
    if tok < 0 or tok > cap:
        raise ValueError(f"tokens must be within [0, {cap}], got {tok}")
    return min(Fraction(cap), tok + rate * el)


def _check_number(value: object, name: str) -> Number:
    if isinstance(value, bool) or not isinstance(value, (int, Fraction)):
        raise TypeError(f"{name} must be an int or Fraction, got {type(value).__name__}")
    return value


def wait_ticks_for(
    tokens: Number, cost: int, refill_rate: Number, capacity: int
) -> int:
    """Ticks needed for ``tokens`` to reach ``cost``; 0 if already available."""
    cap = _check_int(capacity, "capacity")
    if cap < 1:
        raise ValueError(f"capacity must be >= 1, got {cap}")
    c = _check_cost(cost, cap)
    tok = Fraction(_check_number(tokens, "tokens"))
    if tok < 0 or tok > cap:
        raise ValueError(f"tokens must be within [0, {cap}], got {tok}")
    rate = _check_rate(refill_rate)
    missing = Fraction(c) - tok
    if missing <= 0:
        return 0
    return math.ceil(missing / rate)


@dataclass
class _BucketState:
    tokens: Fraction
    last: Optional[int]


class MultiKeyTokenBucket:
    """A set of independent token buckets addressed by key.

    Buckets are created from :class:`BucketSpec` records and start full.
    Each bucket must be queried with non-decreasing ticks.
    """

    def __init__(self, specs: Sequence[BucketSpec]) -> None:
        if not isinstance(specs, (list, tuple)):
            raise TypeError(
                f"specs must be a list or tuple, got {type(specs).__name__}"
            )
        self._specs: Dict[str, BucketSpec] = {}
        for spec in specs:
            if not isinstance(spec, BucketSpec):
                raise TypeError(
                    f"every spec must be a BucketSpec, got {type(spec).__name__}"
                )
            if spec.key in self._specs:
                raise ValueError(f"duplicate bucket key {spec.key!r}")
            self._specs[spec.key] = spec
        self._state: Dict[str, _BucketState] = {}

    # ----- queries -------------------------------------------------------

    def keys(self) -> List[str]:
        """Configured keys in sorted order."""
        return sorted(self._specs)

    def _spec(self, key: object) -> BucketSpec:
        k = _check_key(key)
        spec = self._specs.get(k)
        if spec is None:
            raise KeyError(k)
        return spec

    def _project(self, key: str, now: int) -> Fraction:
        """Tokens available for ``key`` at ``now`` without mutating state."""
        spec = self._specs[key]
        state = self._state.get(key)
        if state is None or state.last is None:
            return Fraction(spec.capacity)
        if now < state.last:
            raise ValueError(
                f"now={now} is earlier than last update {state.last} for key {key!r}"
            )
        return min(
            Fraction(spec.capacity),
            state.tokens + spec.refill_rate * (now - state.last),
        )

    def available(self, key: object, now: object) -> Fraction:
        """Tokens available for ``key`` at tick ``now``."""
        spec = self._spec(key)
        t = _check_tick(now)
        return self._project(spec.key, t)

    def wait_time(self, key: object, now: object, cost: object = 1) -> int:
        """Ticks from ``now`` until ``cost`` tokens are available for ``key``."""
        spec = self._spec(key)
        t = _check_tick(now)
        c = _check_cost(cost, spec.capacity)
        return wait_ticks_for(
            self._project(spec.key, t), c, spec.refill_rate, spec.capacity
        )

    def snapshot(self, now: object) -> Tuple[BucketSnapshot, ...]:
        """Token levels of every bucket at ``now``, ordered by key."""
        t = _check_tick(now)
        out = []
        for key in self.keys():
            spec = self._specs[key]
            out.append(
                BucketSnapshot(key, self._project(key, t), spec.capacity)
            )
        return tuple(out)

    # ----- mutations -----------------------------------------------------

    def try_acquire(self, key: object, now: object, cost: object = 1) -> AcquireResult:
        """Take ``cost`` tokens from ``key`` if available, else take nothing."""
        spec = self._spec(key)
        t = _check_tick(now)
        c = _check_cost(cost, spec.capacity)
        tokens = self._project(spec.key, t)
        if tokens >= c:
            remaining = tokens - c
            self._state[spec.key] = _BucketState(remaining, t)
            return AcquireResult(spec.key, True, remaining, 0)
        wait = wait_ticks_for(tokens, c, spec.refill_rate, spec.capacity)
        self._state[spec.key] = _BucketState(tokens, t)
        return AcquireResult(spec.key, False, tokens, wait)

    def try_acquire_many(
        self, requests: object, now: object
    ) -> MultiAcquireResult:
        """Atomically take tokens from several keys; all or nothing.

        ``requests`` is a list or tuple of ``(key, cost)`` pairs.  Keys must be
        unique.  An empty request list is trivially allowed.
        """
        if not isinstance(requests, (list, tuple)):
            raise TypeError(
                f"requests must be a list or tuple, got {type(requests).__name__}"
            )
        t = _check_tick(now)
        parsed: Dict[str, int] = {}
        for record in requests:
            if not isinstance(record, (list, tuple)) or len(record) != 2:
                raise ValueError("each request must be a (key, cost) pair")
            spec = self._spec(record[0])
            if spec.key in parsed:
                raise ValueError(f"duplicate request key {spec.key!r}")
            parsed[spec.key] = _check_cost(record[1], spec.capacity)

        keys = sorted(parsed)
        projected = {k: self._project(k, t) for k in keys}
        results = []
        all_ok = True
        worst_wait = 0
        for k in keys:
            spec = self._specs[k]
            c = parsed[k]
            tokens = projected[k]
            if tokens >= c:
                results.append(AcquireResult(k, True, tokens - c, 0))
            else:
                all_ok = False
                wait = wait_ticks_for(tokens, c, spec.refill_rate, spec.capacity)
                worst_wait = max(worst_wait, wait)
                results.append(AcquireResult(k, False, tokens, wait))

        if all_ok:
            for r in results:
                self._state[r.key] = _BucketState(r.remaining, t)
            return MultiAcquireResult(True, tuple(results), 0)
        return MultiAcquireResult(False, tuple(results), worst_wait)
