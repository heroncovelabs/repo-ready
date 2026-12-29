"""Deterministic multi-key token bucket rate limiter (variant d29a-201).

Each key owns an independent bucket holding at most ``capacity`` tokens and
refilling continuously at ``refill_per_second`` tokens per second.  A request
costing ``cost`` tokens is allowed when the bucket holds at least that many
tokens; otherwise it is denied and no tokens are taken.  ``burst_limit`` caps
the cost of any single request (it defaults to ``capacity``).

Time is never read from the clock.  Callers pass ``now`` in seconds; for each
key, ``now`` must not move backwards.  Identical inputs therefore always give
identical outputs.

Only the standard library is used.  Invalid arguments raise ``TypeError`` when
the type is wrong and ``ValueError`` when the value is out of range.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

__all__ = [
    "VARIANT",
    "AcquireResult",
    "BucketConfig",
    "BucketState",
    "Request",
    "TokenBucketLimiter",
    "replay",
]

VARIANT = "d29a-201"

_MAX_FLOAT = 1.0e300  # far above any sensible capacity or rate; bounds float math


def _check_int(name: str, value: object, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _check_rate(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError as exc:  # huge int does not fit in a float
        raise ValueError(f"{name} is too large") from exc
    if not math.isfinite(number) or number <= 0.0 or number > _MAX_FLOAT:
        raise ValueError(f"{name} must be a finite number > 0, got {value}")
    return number


def _check_time(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} is too large") from exc
    if not math.isfinite(number) or number < 0.0 or number > _MAX_FLOAT:
        raise ValueError(f"{name} must be a finite number >= 0, got {value}")
    return number


def _check_key(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"key must be a str, got {type(value).__name__}")
    if value == "":
        raise ValueError("key must be a non-empty str")
    return value


@dataclass(frozen=True)
class BucketConfig:
    """Parameters of one bucket.

    ``capacity`` is the maximum number of stored tokens and also the initial
    fill of a new bucket.  ``burst_limit`` is the largest cost one request may
    ask for; ``None`` means ``capacity``.
    """

    capacity: int
    refill_per_second: float
    burst_limit: int | None = None

    def __post_init__(self) -> None:
        capacity = _check_int("capacity", self.capacity, 1)
        rate = _check_rate("refill_per_second", self.refill_per_second)
        if self.burst_limit is None:
            burst = capacity
        else:
            burst = _check_int("burst_limit", self.burst_limit, 1)
            if burst > capacity:
                raise ValueError(
                    f"burst_limit ({burst}) must not exceed capacity ({capacity})"
                )
        object.__setattr__(self, "capacity", capacity)
        object.__setattr__(self, "refill_per_second", rate)
        object.__setattr__(self, "burst_limit", burst)


@dataclass(frozen=True)
class Request:
    """One acquire request: which key, at what time, for how many tokens."""

    key: str
    now: float
    cost: int = 1

    def __post_init__(self) -> None:
        _check_key(self.key)
        _check_time("now", self.now)
        _check_int("cost", self.cost, 1)
        object.__setattr__(self, "now", float(self.now))


@dataclass(frozen=True)
class AcquireResult:
    """Outcome of one acquire.

    ``remaining`` is the token count after the decision.  ``retry_after`` is
    the number of seconds until the request would be allowed (``0.0`` when it
    was allowed).
    """

    key: str
    allowed: bool
    remaining: float
    retry_after: float


@dataclass(frozen=True)
class BucketState:
    """Snapshot of one key's bucket as of its last update."""

    key: str
    tokens: float
    updated_at: float


@dataclass
class _Bucket:
    config: BucketConfig
    tokens: float
    updated_at: float


@dataclass
class TokenBucketLimiter:
    """Multi-key token bucket limiter.

    Keys are created on first use with ``default_config`` (or the config from
    ``configure``), starting full.  Methods that take ``now`` require it not to
    be earlier than the last time that key was updated.
    """

    default_config: BucketConfig
    _configs: dict[str, BucketConfig] = field(default_factory=dict, init=False)
    _buckets: dict[str, _Bucket] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.default_config, BucketConfig):
            raise TypeError(
                "default_config must be a BucketConfig, "
                f"got {type(self.default_config).__name__}"
            )

    def configure(self, key: str, config: BucketConfig) -> None:
        """Set a per-key config.  Only valid before the key has been used."""
        key = _check_key(key)
        if not isinstance(config, BucketConfig):
            raise TypeError(f"config must be a BucketConfig, got {type(config).__name__}")
        if key in self._buckets:
            raise ValueError(f"key {key!r} is already in use; configure it first")
        self._configs[key] = config

    def _config_for(self, key: str) -> BucketConfig:
        return self._configs.get(key, self.default_config)

    def _refilled(self, key: str, now: float) -> tuple[float, float, BucketConfig]:
        """Return (tokens, updated_at, config) for ``key`` projected to ``now``
        without mutating state."""
        bucket = self._buckets.get(key)
        if bucket is None:
            config = self._config_for(key)
            return float(config.capacity), now, config
        if now < bucket.updated_at:
            raise ValueError(
                f"now ({now}) is earlier than last update ({bucket.updated_at}) "
                f"for key {key!r}"
            )
        config = bucket.config
        elapsed = now - bucket.updated_at
        tokens = min(
            float(config.capacity),
            bucket.tokens + elapsed * config.refill_per_second,
        )
        return tokens, now, config

    @staticmethod
    def _check_cost(cost: object, config: BucketConfig) -> int:
        _check_int("cost", cost, 1)
        if cost > config.burst_limit:  # type: ignore[operator]
            raise ValueError(
                f"cost ({cost}) exceeds burst_limit ({config.burst_limit})"
            )
        return cost  # type: ignore[return-value]

    def acquire(self, key: str, now: float, cost: int = 1) -> AcquireResult:
        """Take ``cost`` tokens for ``key`` at time ``now`` if available.

        A denied request still refills the bucket up to ``now`` but takes no
        tokens.
        """
        key = _check_key(key)
        now = _check_time("now", now)
        tokens, updated_at, config = self._refilled(key, now)
        cost = self._check_cost(cost, config)
        if tokens >= cost:
            tokens -= cost
            allowed = True
            retry_after = 0.0
        else:
            allowed = False
            retry_after = (cost - tokens) / config.refill_per_second
        self._buckets[key] = _Bucket(config=config, tokens=tokens, updated_at=updated_at)
        return AcquireResult(
            key=key, allowed=allowed, remaining=tokens, retry_after=retry_after
        )

    def wait_time(self, key: str, now: float, cost: int = 1) -> float:
        """Seconds from ``now`` until ``cost`` tokens would be available.

        Does not change state.  Returns ``0.0`` if the request would be allowed
        right now.
        """
        key = _check_key(key)
        now = _check_time("now", now)
        tokens, _, config = self._refilled(key, now)
        cost = self._check_cost(cost, config)
        if tokens >= cost:
            return 0.0
        return (cost - tokens) / config.refill_per_second

    def peek(self, key: str, now: float) -> float:
        """Tokens available to ``key`` at ``now``.  Does not change state."""
        key = _check_key(key)
        now = _check_time("now", now)
        tokens, _, _ = self._refilled(key, now)
        return tokens

    def snapshot(self) -> tuple[BucketState, ...]:
        """State of every used key, sorted by key."""
        return tuple(
            BucketState(key=key, tokens=bucket.tokens, updated_at=bucket.updated_at)
            for key, bucket in sorted(self._buckets.items())
        )


def replay(
    config: BucketConfig, requests: Iterable[Request]
) -> tuple[AcquireResult, ...]:
    """Run ``requests`` in the given order through a fresh limiter.

    Returns one result per request, in input order.  An empty input gives an
    empty tuple.  Every record must be a :class:`Request`.
    """
    if not isinstance(config, BucketConfig):
        raise TypeError(f"config must be a BucketConfig, got {type(config).__name__}")
    if isinstance(requests, (str, bytes, Mapping)) or not isinstance(requests, Iterable):
        raise TypeError("requests must be an iterable of Request records")
    limiter = TokenBucketLimiter(config)
    results: list[AcquireResult] = []
    for index, record in enumerate(requests):
        if not isinstance(record, Request):
            raise TypeError(
                f"record {index} must be a Request, got {type(record).__name__}"
            )
        results.append(limiter.acquire(record.key, record.now, record.cost))
    return tuple(results)
