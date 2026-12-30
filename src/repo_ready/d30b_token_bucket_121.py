"""Deterministic multi-key token bucket rate limiter (variant d30b-121).

Each key owns an independent bucket that starts full. A bucket holds at most
``capacity`` tokens (the burst ceiling) and refills at ``refill_per_second``
tokens per second of caller-supplied time.

Determinism
-----------
No wall clock is read: every operation takes an explicit ``now_ms`` integer
(milliseconds on a caller-chosen monotonic clock). All arithmetic is exact
integer arithmetic. Tokens are tracked internally as *milli-tokens* (1 token =
1000 milli-tokens), so refill of ``elapsed_ms * refill_per_second`` milli-tokens
is exact and no fractional remainder is ever lost.

Errors
------
* ``TypeError`` when an argument has the wrong type (``bool`` is never accepted
  where an ``int`` is required).
* ``ValueError`` when a value has the right type but is out of range, is
  malformed, or when a key's clock moves backwards.

Only the Python standard library is used.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "AcquireResult",
    "BucketConfig",
    "BucketState",
    "MILLI_PER_TOKEN",
    "TokenBucketLimiter",
    "refill",
]

MILLI_PER_TOKEN = 1000


def _require_int(name: str, value: object, minimum: int | None = None) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _require_key(key: object) -> str:
    if not isinstance(key, str):
        raise TypeError(f"key must be a str, got {type(key).__name__}")
    if key == "":
        raise ValueError("key must be a non-empty str")
    return key


@dataclass(frozen=True)
class BucketConfig:
    """Burst ceiling and refill rate shared by every key of a limiter.

    ``capacity`` is the maximum number of whole tokens a bucket can hold, so it
    is also the largest burst a key can take at once. ``refill_per_second`` is
    the steady-state rate in whole tokens per second.
    """

    capacity: int
    refill_per_second: int

    def __post_init__(self) -> None:
        _require_int("capacity", self.capacity, minimum=1)
        _require_int("refill_per_second", self.refill_per_second, minimum=1)


@dataclass(frozen=True)
class BucketState:
    """Milli-token level of one bucket and the time it was last brought up to date."""

    milli_tokens: int
    last_ms: int

    def __post_init__(self) -> None:
        _require_int("milli_tokens", self.milli_tokens, minimum=0)
        _require_int("last_ms", self.last_ms, minimum=0)

    @property
    def tokens(self) -> int:
        """Whole tokens available (fractional part floored)."""
        return self.milli_tokens // MILLI_PER_TOKEN


@dataclass(frozen=True)
class AcquireResult:
    """Outcome of one acquire attempt.

    ``remaining`` is the whole-token balance after the attempt.
    ``retry_after_ms`` is 0 when allowed, otherwise the exact number of
    milliseconds (rounded up) until the request would be allowed.
    """

    key: str
    allowed: bool
    cost: int
    remaining: int
    retry_after_ms: int


def refill(state: BucketState, now_ms: int, config: BucketConfig) -> BucketState:
    """Return ``state`` brought forward to ``now_ms`` under ``config``.

    Raises ``ValueError`` if ``now_ms`` is earlier than ``state.last_ms``.
    """
    if not isinstance(state, BucketState):
        raise TypeError(f"state must be a BucketState, got {type(state).__name__}")
    if not isinstance(config, BucketConfig):
        raise TypeError(f"config must be a BucketConfig, got {type(config).__name__}")
    _require_int("now_ms", now_ms, minimum=0)
    if now_ms < state.last_ms:
        raise ValueError(
            f"now_ms {now_ms} is earlier than last update {state.last_ms}"
        )
    ceiling = config.capacity * MILLI_PER_TOKEN
    elapsed = now_ms - state.last_ms
    milli = min(ceiling, state.milli_tokens + elapsed * config.refill_per_second)
    return BucketState(milli_tokens=milli, last_ms=now_ms)


def _wait_ms(milli_tokens: int, need_milli: int, refill_per_second: int) -> int:
    """Exact milliseconds until ``need_milli`` is available, rounded up."""
    if milli_tokens >= need_milli:
        return 0
    deficit = need_milli - milli_tokens
    return -(-deficit // refill_per_second)


class TokenBucketLimiter:
    """Independent token buckets keyed by ``str``, all sharing one config."""

    def __init__(self, config: BucketConfig) -> None:
        if not isinstance(config, BucketConfig):
            raise TypeError(f"config must be a BucketConfig, got {type(config).__name__}")
        self._config = config
        self._buckets: dict[str, BucketState] = {}

    @property
    def config(self) -> BucketConfig:
        return self._config

    def keys(self) -> tuple[str, ...]:
        """Keys that have a bucket, in sorted order."""
        return tuple(sorted(self._buckets))

    def state(self, key: str) -> BucketState | None:
        """Last stored state for ``key`` (not refilled), or ``None`` if unseen."""
        _require_key(key)
        return self._buckets.get(key)

    def _current(self, key: str, now_ms: int, cost: int) -> BucketState:
        """Refilled state for ``key``; a new key starts with a full bucket."""
        _require_int("now_ms", now_ms, minimum=0)
        _require_int("cost", cost, minimum=1)
        if cost > self._config.capacity:
            raise ValueError(
                f"cost {cost} exceeds burst capacity {self._config.capacity}"
            )
        existing = self._buckets.get(key)
        if existing is None:
            return BucketState(
                milli_tokens=self._config.capacity * MILLI_PER_TOKEN, last_ms=now_ms
            )
        return refill(existing, now_ms, self._config)

    def wait_time_ms(self, key: str, now_ms: int, cost: int = 1) -> int:
        """Milliseconds until ``cost`` tokens are available; 0 if already available.

        Does not change any bucket state.
        """
        _require_key(key)
        current = self._current(key, now_ms, cost)
        return _wait_ms(
            current.milli_tokens,
            cost * MILLI_PER_TOKEN,
            self._config.refill_per_second,
        )

    def try_acquire(self, key: str, now_ms: int, cost: int = 1) -> AcquireResult:
        """Take ``cost`` tokens from ``key``'s bucket if enough are available.

        A denied attempt consumes nothing but still records the refill up to
        ``now_ms``.
        """
        _require_key(key)
        current = self._current(key, now_ms, cost)
        need = cost * MILLI_PER_TOKEN
        if current.milli_tokens >= need:
            updated = BucketState(current.milli_tokens - need, now_ms)
            allowed, retry = True, 0
        else:
            updated = current
            allowed = False
            retry = _wait_ms(
                current.milli_tokens, need, self._config.refill_per_second
            )
        self._buckets[key] = updated
        return AcquireResult(
            key=key,
            allowed=allowed,
            cost=cost,
            remaining=updated.tokens,
            retry_after_ms=retry,
        )

    def try_acquire_batch(
        self, requests: Iterable[tuple[str, int]], now_ms: int
    ) -> tuple[AcquireResult, ...]:
        """Apply ``(key, cost)`` requests in the order given, all at ``now_ms``.

        Every record is validated before any bucket changes, so a malformed
        record leaves the limiter untouched.
        """
        if isinstance(requests, (str, bytes)) or not isinstance(requests, Iterable):
            raise TypeError("requests must be an iterable of (key, cost) records")
        _require_int("now_ms", now_ms, minimum=0)
        records: list[tuple[str, int]] = []
        for index, record in enumerate(requests):
            if not isinstance(record, (tuple, list)):
                raise TypeError(
                    f"request {index} must be a (key, cost) tuple, "
                    f"got {type(record).__name__}"
                )
            if len(record) != 2:
                raise ValueError(
                    f"request {index} must have exactly 2 items, got {len(record)}"
                )
            key = _require_key(record[0])
            cost = _require_int(f"request {index} cost", record[1], minimum=1)
            if cost > self._config.capacity:
                raise ValueError(
                    f"request {index} cost {cost} exceeds burst capacity "
                    f"{self._config.capacity}"
                )
            records.append((key, cost))
        return tuple(self.try_acquire(key, now_ms, cost) for key, cost in records)
