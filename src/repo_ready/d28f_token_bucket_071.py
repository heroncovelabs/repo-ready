"""Deterministic multi-key token bucket rate limiter with burst ceilings.

Pure standard library.  Time is an integer number of milliseconds supplied by
the caller, so results never depend on the wall clock.  Token counts are kept
as exact :class:`fractions.Fraction` values, so refill math has no rounding
drift.

- :class:`TokenBucketConfig` describes every bucket: ``capacity`` is the burst
  ceiling (the most tokens a bucket can hold), and ``refill_amount`` tokens
  are added every ``refill_period_ms`` milliseconds.
- :class:`MultiKeyTokenBucket` keeps one bucket per string key.  A bucket
  starts full the first time its key is seen.
- :meth:`MultiKeyTokenBucket.acquire` spends tokens when enough are available
  and otherwise reports how long the caller must wait.
- :meth:`MultiKeyTokenBucket.wait_time_ms` and
  :meth:`MultiKeyTokenBucket.available` are read-only estimates.

Clocks must not run backwards for a key: a ``now_ms`` earlier than the last
time seen for that key raises :class:`ValueError`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from fractions import Fraction

__all__ = [
    "AcquireResult",
    "MultiKeyTokenBucket",
    "TokenBucketConfig",
    "refill_tokens",
    "wait_time_ms_for",
]


def _check_int(value: object, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


@dataclass(frozen=True)
class TokenBucketConfig:
    """Shape of every bucket.

    ``capacity``: burst ceiling in tokens (>= 1).
    ``refill_amount``: tokens added per refill period (>= 1).
    ``refill_period_ms``: length of one refill period in milliseconds (>= 1).
    """

    capacity: int
    refill_amount: int
    refill_period_ms: int

    def __post_init__(self) -> None:
        _check_int(self.capacity, "capacity", 1)
        _check_int(self.refill_amount, "refill_amount", 1)
        _check_int(self.refill_period_ms, "refill_period_ms", 1)


@dataclass(frozen=True)
class AcquireResult:
    """Outcome of one :meth:`MultiKeyTokenBucket.acquire` call.

    ``tokens_after`` is the bucket level after the call (refilled, and reduced
    by ``cost`` when ``allowed``).  ``wait_ms`` is 0 when allowed, otherwise
    the milliseconds until ``cost`` tokens will be available.
    """

    key: str
    allowed: bool
    cost: int
    tokens_after: Fraction
    wait_ms: int


@dataclass
class _Bucket:
    tokens: Fraction
    last_ms: int


@dataclass
class MultiKeyTokenBucket:
    """Rate limiter holding one token bucket per key, all sharing ``config``."""

    config: TokenBucketConfig
    _buckets: dict[str, _Bucket] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.config, TokenBucketConfig):
            raise TypeError(
                f"config must be a TokenBucketConfig, got {type(self.config).__name__}"
            )

    # -- validation -------------------------------------------------------

    @staticmethod
    def _check_key(key: object) -> str:
        if not isinstance(key, str):
            raise TypeError(f"key must be a str, got {type(key).__name__}")
        if not key:
            raise ValueError("key must be a non-empty string")
        return key

    @staticmethod
    def _check_now(now_ms: object) -> int:
        return _check_int(now_ms, "now_ms", 0)

    def _check_cost(self, cost: object) -> int:
        value = _check_int(cost, "cost", 1)
        if value > self.config.capacity:
            raise ValueError(
                f"cost {value} exceeds bucket capacity {self.config.capacity}"
            )
        return value

    def _view(self, key: str, now_ms: int) -> Fraction:
        """Tokens in ``key``'s bucket at ``now_ms``, without storing anything."""
        bucket = self._buckets.get(key)
        if bucket is None:
            return Fraction(self.config.capacity)
        if now_ms < bucket.last_ms:
            raise ValueError(
                f"now_ms {now_ms} is earlier than last seen time {bucket.last_ms} "
                f"for key {key!r}"
            )
        return refill_tokens(bucket.tokens, now_ms - bucket.last_ms, self.config)

    # -- public API -------------------------------------------------------

    def acquire(self, key: object, now_ms: object, cost: object = 1) -> AcquireResult:
        """Try to take ``cost`` tokens from ``key``'s bucket at ``now_ms``."""
        k = self._check_key(key)
        now = self._check_now(now_ms)
        n = self._check_cost(cost)
        tokens = self._view(k, now)
        if tokens >= n:
            tokens -= n
            allowed, wait = True, 0
        else:
            allowed = False
            wait = wait_time_ms_for(tokens, n, self.config)
        self._buckets[k] = _Bucket(tokens=tokens, last_ms=now)
        return AcquireResult(
            key=k, allowed=allowed, cost=n, tokens_after=tokens, wait_ms=wait
        )

    def wait_time_ms(self, key: object, now_ms: object, cost: object = 1) -> int:
        """Milliseconds until ``cost`` tokens are available; 0 if already available."""
        k = self._check_key(key)
        now = self._check_now(now_ms)
        n = self._check_cost(cost)
        tokens = self._view(k, now)
        return wait_time_ms_for(tokens, n, self.config)

    def available(self, key: object, now_ms: object) -> Fraction:
        """Tokens in ``key``'s bucket at ``now_ms`` (not stored)."""
        k = self._check_key(key)
        now = self._check_now(now_ms)
        tokens = self._view(k, now)
        return tokens

    def keys(self) -> tuple[str, ...]:
        """Keys seen so far, in sorted order."""
        return tuple(sorted(self._buckets))

    def snapshot(self) -> Mapping[str, tuple[Fraction, int]]:
        """Stored ``(tokens, last_ms)`` per key, in sorted key order."""
        return {k: (b.tokens, b.last_ms) for k, b in sorted(self._buckets.items())}


def refill_tokens(tokens: Fraction, elapsed_ms: int, config: TokenBucketConfig) -> Fraction:
    """Tokens after ``elapsed_ms`` of refill, capped at the burst ceiling."""
    if not isinstance(tokens, Fraction):
        raise TypeError(f"tokens must be a Fraction, got {type(tokens).__name__}")
    if not isinstance(config, TokenBucketConfig):
        raise TypeError(
            f"config must be a TokenBucketConfig, got {type(config).__name__}"
        )
    elapsed = _check_int(elapsed_ms, "elapsed_ms", 0)
    gained = Fraction(elapsed * config.refill_amount, config.refill_period_ms)
    return min(Fraction(config.capacity), tokens + gained)


def wait_time_ms_for(tokens: Fraction, cost: int, config: TokenBucketConfig) -> int:
    """Smallest whole number of ms after which ``cost`` tokens are available."""
    if not isinstance(tokens, Fraction):
        raise TypeError(f"tokens must be a Fraction, got {type(tokens).__name__}")
    if not isinstance(config, TokenBucketConfig):
        raise TypeError(
            f"config must be a TokenBucketConfig, got {type(config).__name__}"
        )
    n = _check_int(cost, "cost", 1)
    if n > config.capacity:
        raise ValueError(f"cost {n} exceeds bucket capacity {config.capacity}")
    if tokens >= n:
        return 0
    missing = Fraction(n) - tokens
    # ceil(missing * period / amount) using exact integer arithmetic.
    numerator = missing.numerator * config.refill_period_ms
    denominator = missing.denominator * config.refill_amount
    return -(-numerator // denominator)
