"""Per-endpoint client request budgets on a deterministic token-bucket schedule.

Each endpoint of a public repo or private repo bridge client gets its own
bucket described by a :class:`BucketConfig`: it holds at most ``capacity``
tokens and gains ``refill_tokens`` tokens every ``refill_interval_ms``
milliseconds.  All arithmetic is exact integer arithmetic on caller-supplied
millisecond timestamps, so a Graded run replays identically: no wall clock,
no randomness, no floating point.

:class:`RateLimitBudgeter` charges requests with :meth:`~RateLimitBudgeter.acquire`
and reports a :class:`BudgetDecision` that includes the exact delay until the
request would fit.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass


class RateLimitBudgetError(ValueError):
    """Raised for invalid configuration, endpoints, costs or timestamps."""


def _require_int(name: str, value: object, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise RateLimitBudgetError(f"{name} must be an integer, got {value!r}")
    if value < minimum:
        raise RateLimitBudgetError(f"{name} must be >= {minimum}, got {value}")
    return value


@dataclass(frozen=True)
class BucketConfig:
    """Token-bucket schedule: ``refill_tokens`` every ``refill_interval_ms``."""

    capacity: int
    refill_tokens: int
    refill_interval_ms: int

    def __post_init__(self) -> None:
        _require_int("capacity", self.capacity, 1)
        _require_int("refill_tokens", self.refill_tokens, 1)
        _require_int("refill_interval_ms", self.refill_interval_ms, 1)


@dataclass(frozen=True)
class BudgetDecision:
    """Outcome of one :meth:`RateLimitBudgeter.acquire` call."""

    endpoint: str
    allowed: bool
    cost: int
    remaining: int
    retry_after_ms: int


@dataclass(frozen=True)
class EndpointSnapshot:
    """Read-only view of one endpoint bucket at a point in time."""

    endpoint: str
    capacity: int
    tokens: int
    allowed_count: int
    denied_count: int


class _Bucket:
    """Mutable bucket state; the level is stored scaled by the refill interval."""

    def __init__(self, config: BucketConfig, now_ms: int) -> None:
        self.config = config
        self.level = config.capacity * config.refill_interval_ms
        self.last_ms = now_ms
        self.allowed = 0
        self.denied = 0

    def advance(self, now_ms: int) -> None:
        cfg = self.config
        elapsed = now_ms - self.last_ms
        self.last_ms = now_ms
        full = cfg.capacity * cfg.refill_interval_ms
        self.level = min(full, self.level + elapsed * cfg.refill_tokens)

    @property
    def tokens(self) -> int:
        return self.level // self.config.refill_interval_ms


class RateLimitBudgeter:
    """Tracks request budgets for a set of named endpoints."""

    def __init__(
        self,
        configs: Mapping[str, BucketConfig] | None = None,
        *,
        start_ms: int = 0,
    ) -> None:
        self._clock_ms = _require_int("start_ms", start_ms, 0)
        self._buckets: dict[str, _Bucket] = {}
        for endpoint, config in (configs or {}).items():
            self.register(endpoint, config)

    def register(self, endpoint: str, config: BucketConfig) -> None:
        """Add an endpoint with a full bucket as of the latest seen time."""
        self._check_endpoint(endpoint)
        if endpoint in self._buckets:
            raise RateLimitBudgetError(f"endpoint already registered: {endpoint!r}")
        if not isinstance(config, BucketConfig):
            raise RateLimitBudgetError("config must be a BucketConfig")
        self._buckets[endpoint] = _Bucket(config, self._clock_ms)

    def endpoints(self) -> tuple[str, ...]:
        """Registered endpoints in sorted order."""
        return tuple(sorted(self._buckets))

    def acquire(self, endpoint: str, now_ms: int, cost: int = 1) -> BudgetDecision:
        """Try to spend ``cost`` tokens; denied requests spend nothing."""
        bucket = self._bucket(endpoint)
        _require_int("cost", cost, 1)
        self._tick(bucket, now_ms)
        cfg = bucket.config
        if cost > cfg.capacity:
            bucket.denied += 1
            raise RateLimitBudgetError(
                f"cost {cost} exceeds capacity {cfg.capacity} for endpoint {endpoint!r}"
            )
        needed = cost * cfg.refill_interval_ms
        if bucket.level >= needed:
            bucket.level -= needed
            bucket.allowed += 1
            return BudgetDecision(endpoint, True, cost, bucket.tokens, 0)
        bucket.denied += 1
        missing = needed - bucket.level
        retry = -(-missing // cfg.refill_tokens)
        return BudgetDecision(endpoint, False, cost, bucket.tokens, retry)

    def snapshot(self, endpoint: str, now_ms: int) -> EndpointSnapshot:
        """Bucket state after refilling up to ``now_ms``."""
        bucket = self._bucket(endpoint)
        self._tick(bucket, now_ms)
        return EndpointSnapshot(
            endpoint,
            bucket.config.capacity,
            bucket.tokens,
            bucket.allowed,
            bucket.denied,
        )

    def snapshots(self, now_ms: int) -> tuple[EndpointSnapshot, ...]:
        """Snapshots of every endpoint, sorted by endpoint name."""
        return tuple(self.snapshot(name, now_ms) for name in self.endpoints())

    def _tick(self, bucket: _Bucket, now_ms: int) -> None:
        _require_int("now_ms", now_ms, 0)
        if now_ms < bucket.last_ms:
            raise RateLimitBudgetError(
                f"now_ms {now_ms} is earlier than last seen time {bucket.last_ms}"
            )
        bucket.advance(now_ms)
        self._clock_ms = max(self._clock_ms, now_ms)

    def _bucket(self, endpoint: str) -> _Bucket:
        self._check_endpoint(endpoint)
        try:
            return self._buckets[endpoint]
        except KeyError:
            raise RateLimitBudgetError(f"unknown endpoint: {endpoint!r}") from None

    @staticmethod
    def _check_endpoint(endpoint: object) -> None:
        if not isinstance(endpoint, str) or not endpoint.strip():
            raise RateLimitBudgetError("endpoint must be a non-empty string")


def plan_schedule(
    config: BucketConfig, request_times_ms: Sequence[int], cost: int = 1
) -> list[BudgetDecision]:
    """Replay ``request_times_ms`` against one fresh bucket."""
    budgeter = RateLimitBudgeter({"endpoint": config})
    return [budgeter.acquire("endpoint", t, cost) for t in request_times_ms]
