"""Deterministic multi-key token bucket rate limiter (variant d30a-051).

Pure standard library.  Each key owns an independent bucket that starts full
at :attr:`BucketPolicy.capacity` tokens (the burst ceiling).  Tokens refill at
``refill_tokens`` per ``refill_period_ms`` milliseconds, never exceeding the
capacity.

All arithmetic is exact: token counts are :class:`fractions.Fraction` values
and time is an integer number of milliseconds supplied by the caller, so the
same sequence of calls always yields the same results.  Clocks are per key and
must not move backwards for a given key.

Public API:

- :class:`BucketPolicy`: validated, immutable limiter configuration.
- :class:`AcquireResult`: outcome of one :meth:`MultiKeyTokenBucket.try_acquire`.
- :class:`MultiKeyTokenBucket`: the limiter itself, with ``available``,
  ``try_acquire``, ``wait_time_ms`` and ``snapshot``.
- :func:`simulate`: replays ``(key, now_ms, cost)`` requests in order.

Errors: a wrong type raises :class:`TypeError`; a right type with a value out
of range raises :class:`ValueError`.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction
from math import ceil

__all__ = [
    "AcquireResult",
    "BucketPolicy",
    "BucketSnapshot",
    "MultiKeyTokenBucket",
    "simulate",
]


def _check_int(name: str, value: object, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _check_key(key: object) -> str:
    if not isinstance(key, str):
        raise TypeError(f"key must be a str, got {type(key).__name__}")
    if not key:
        raise ValueError("key must be a non-empty str")
    return key


@dataclass(frozen=True)
class BucketPolicy:
    """Limiter configuration.

    - ``capacity``: burst ceiling in tokens, >= 1; buckets start full.
    - ``refill_tokens``: tokens added per refill period, >= 1.
    - ``refill_period_ms``: length of the refill period in milliseconds, >= 1.
    """

    capacity: int
    refill_tokens: int
    refill_period_ms: int

    def __post_init__(self) -> None:
        _check_int("capacity", self.capacity, 1)
        _check_int("refill_tokens", self.refill_tokens, 1)
        _check_int("refill_period_ms", self.refill_period_ms, 1)


@dataclass(frozen=True)
class AcquireResult:
    """Outcome of one acquire attempt.

    - ``key``: the bucket that was charged or refused.
    - ``allowed``: whether ``cost`` tokens were taken.
    - ``remaining``: whole tokens left in the bucket after the attempt.
    - ``retry_after_ms``: 0 when allowed, otherwise the smallest number of
      milliseconds to wait before the same request would be allowed.
    """

    key: str
    allowed: bool
    remaining: int
    retry_after_ms: int


@dataclass(frozen=True)
class BucketSnapshot:
    """Read-only view of one bucket: whole tokens and last update time."""

    key: str
    tokens: int
    updated_at_ms: int


@dataclass(frozen=True)
class _State:
    tokens: Fraction
    updated_at_ms: int


class MultiKeyTokenBucket:
    """Rate limiter holding one token bucket per key.

    ``start_ms`` is the time at which keys first seen are considered created
    (their bucket is full at that moment); it is used as the initial clock for
    keys that have not been touched yet, and is validated like any other time.
    """

    def __init__(self, policy: BucketPolicy, *, start_ms: int = 0) -> None:
        if not isinstance(policy, BucketPolicy):
            raise TypeError(
                f"policy must be a BucketPolicy, got {type(policy).__name__}"
            )
        self._policy = policy
        self._start_ms = _check_int("start_ms", start_ms, 0)
        self._states: dict[str, _State] = {}

    @property
    def policy(self) -> BucketPolicy:
        return self._policy

    def _state_at(self, key: object, now_ms: object) -> tuple[str, Fraction, int]:
        """Validate inputs and return ``(key, tokens_at_now, now_ms)`` without mutating."""
        k = _check_key(key)
        now = _check_int("now_ms", now_ms, 0)
        state = self._states.get(k)
        if state is None:
            if now < self._start_ms:
                raise ValueError(
                    f"now_ms {now} is before start_ms {self._start_ms}"
                )
            return k, Fraction(self._policy.capacity), now
        if now < state.updated_at_ms:
            raise ValueError(
                f"now_ms {now} is before last update {state.updated_at_ms} "
                f"for key {k!r}"
            )
        elapsed = now - state.updated_at_ms
        refilled = state.tokens + Fraction(
            elapsed * self._policy.refill_tokens, self._policy.refill_period_ms
        )
        return k, min(refilled, Fraction(self._policy.capacity)), now

    def available(self, key: str, now_ms: int) -> int:
        """Whole tokens available to ``key`` at ``now_ms``; does not mutate."""
        _, tokens, _ = self._state_at(key, now_ms)
        return int(tokens)  # floor, tokens are non-negative

    def wait_time_ms(self, key: str, now_ms: int, cost: int = 1) -> int:
        """Milliseconds from ``now_ms`` until ``cost`` tokens can be taken.

        Returns 0 when the request would be allowed now. Does not mutate.
        Raises ValueError if ``cost`` exceeds the burst capacity, since such a
        request can never be satisfied.
        """
        _check_int("cost", cost, 1)
        if cost > self._policy.capacity:
            raise ValueError(
                f"cost {cost} exceeds capacity {self._policy.capacity}"
            )
        _, tokens, _ = self._state_at(key, now_ms)
        deficit = Fraction(cost) - tokens
        if deficit <= 0:
            return 0
        needed = deficit * self._policy.refill_period_ms / self._policy.refill_tokens
        return ceil(needed)

    def try_acquire(self, key: str, now_ms: int, cost: int = 1) -> AcquireResult:
        """Take ``cost`` tokens from ``key`` at ``now_ms`` if available.

        The bucket is refilled up to ``now_ms`` in either case, so a refused
        attempt still advances the key's clock.
        """
        k, tokens, now = self._state_at(key, now_ms)
        wait = self.wait_time_ms(k, now, cost)
        if wait == 0:
            tokens -= cost
            allowed = True
        else:
            allowed = False
        self._states[k] = _State(tokens=tokens, updated_at_ms=now)
        return AcquireResult(
            key=k,
            allowed=allowed,
            remaining=int(tokens),
            retry_after_ms=wait,
        )

    def snapshot(self) -> tuple[BucketSnapshot, ...]:
        """Stored buckets sorted by key. Tokens are floored; no refill applied."""
        return tuple(
            BucketSnapshot(key=k, tokens=int(s.tokens), updated_at_ms=s.updated_at_ms)
            for k, s in sorted(self._states.items())
        )


def simulate(
    policy: BucketPolicy,
    requests: Iterable[tuple[str, int, int]],
    *,
    start_ms: int = 0,
) -> tuple[AcquireResult, ...]:
    """Replay ``(key, now_ms, cost)`` requests in the given order.

    Each record must be a 3-item tuple or list; anything else raises TypeError.
    Returns one :class:`AcquireResult` per request, in the same order.
    """
    limiter = MultiKeyTokenBucket(policy, start_ms=start_ms)
    results: list[AcquireResult] = []
    if isinstance(requests, (str, bytes)) or not isinstance(requests, Iterable):
        raise TypeError("requests must be an iterable of (key, now_ms, cost)")
    for index, record in enumerate(requests):
        if not isinstance(record, (tuple, list)) or len(record) != 3:
            raise TypeError(
                f"request {index} must be a (key, now_ms, cost) tuple, got {record!r}"
            )
        key, now_ms, cost = record
        results.append(limiter.try_acquire(key, now_ms, cost))
    return tuple(results)
