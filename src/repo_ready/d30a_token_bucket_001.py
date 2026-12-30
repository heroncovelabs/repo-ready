"""Deterministic multi-key token bucket rate limiter (variant d30a-001).

Each key owns an independent bucket that holds at most ``capacity`` tokens
(the burst ceiling) and refills continuously at ``rate`` tokens per second.
Time is always supplied by the caller as ``now`` (seconds, any monotonic
origin), so the module never reads a clock and identical inputs always give
identical results.

Refill math: on every observation the stored level is advanced by
``elapsed * rate`` and clamped to ``capacity``.  A request for ``cost`` tokens
is granted only when the refilled level covers it; otherwise nothing is
consumed and the wait until it would be granted is ``(cost - level) / rate``.

Errors: a value of the wrong type raises ``TypeError``; a value of the right
type but outside the documented domain (including NaN, infinities, negative
or non-monotonic times, and booleans used as numbers) raises ``ValueError``.
Only the standard library is used.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Union

__all__ = [
    "AcquireRequest",
    "AcquireResult",
    "BucketConfig",
    "BucketSnapshot",
    "MultiKeyTokenBucket",
    "acquire_batch",
]

Number = Union[int, float]

_MAX_TOKENS_PER_SECOND = 1e12


def _check_number(value: object, name: str) -> float:
    """Return ``value`` as a finite float, rejecting bools and wrong types."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be an int or float, not {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError as exc:  # int too large for a float
        raise ValueError(f"{name} is too large to be represented") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _check_int(value: object, name: str, minimum: int) -> int:
    """Return ``value`` as an int that is at least ``minimum``."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, not {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {value}")
    return value


def _check_key(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"key must be a str, not {type(value).__name__}")
    if not value:
        raise ValueError("key must be a non-empty string")
    return value


def _check_time(value: object, name: str = "now") -> float:
    number = _check_number(value, name)
    if number < 0:
        raise ValueError(f"{name} must be non-negative, got {number}")
    return number


@dataclass(frozen=True)
class BucketConfig:
    """Parameters shared by every bucket of a limiter.

    ``capacity`` is the burst ceiling in whole tokens (at least 1) and
    ``rate`` is the refill speed in tokens per second (finite, positive).
    """

    capacity: int
    rate: float

    def __post_init__(self) -> None:
        _check_int(self.capacity, "capacity", 1)
        rate = _check_number(self.rate, "rate")
        if rate <= 0:
            raise ValueError(f"rate must be positive, got {rate}")
        if rate > _MAX_TOKENS_PER_SECOND:
            raise ValueError(f"rate must not exceed {_MAX_TOKENS_PER_SECOND:g}")
        object.__setattr__(self, "rate", rate)


@dataclass(frozen=True)
class AcquireRequest:
    """One rate-limit request: ``cost`` tokens for ``key`` observed at ``now``."""

    key: str
    now: float
    cost: int = 1

    def __post_init__(self) -> None:
        _check_key(self.key)
        object.__setattr__(self, "now", _check_time(self.now))
        _check_int(self.cost, "cost", 1)


@dataclass(frozen=True)
class AcquireResult:
    """Outcome of one acquire: whether it was granted and what remains."""

    key: str
    granted: bool
    tokens_remaining: float
    wait_seconds: float


@dataclass(frozen=True)
class BucketSnapshot:
    """Read-only view of one key's bucket after refilling to ``now``."""

    key: str
    tokens: float
    capacity: int
    last_updated: float


@dataclass
class _BucketState:
    tokens: float
    last_updated: float


@dataclass
class MultiKeyTokenBucket:
    """Independent token buckets keyed by string, sharing one ``BucketConfig``."""

    config: BucketConfig
    _states: dict[str, _BucketState] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.config, BucketConfig):
            raise TypeError(
                f"config must be a BucketConfig, not {type(self.config).__name__}"
            )

    def _refilled(self, key: str, now: float) -> _BucketState:
        """Return the state for ``key`` advanced to ``now`` (creating it full)."""
        state = self._states.get(key)
        if state is None:
            state = _BucketState(tokens=float(self.config.capacity), last_updated=now)
            self._states[key] = state
            return state
        if now < state.last_updated:
            raise ValueError(
                f"time went backwards for key {key!r}: {now} < {state.last_updated}"
            )
        elapsed = now - state.last_updated
        state.tokens = min(
            float(self.config.capacity), state.tokens + elapsed * self.config.rate
        )
        state.last_updated = now
        return state

    def _check_cost(self, request: AcquireRequest) -> None:
        """Reject a cost that the bucket could never hold."""
        if request.cost > self.config.capacity:
            raise ValueError(
                f"cost {request.cost} exceeds capacity {self.config.capacity}"
            )

    def try_acquire(self, key: object, now: object, cost: object = 1) -> AcquireResult:
        """Consume ``cost`` tokens for ``key`` if available at ``now``.

        A request costing more than ``capacity`` can never be granted, so it
        is rejected with ``ValueError`` rather than reported as a wait.
        """
        request = AcquireRequest(key=key, now=now, cost=cost)  # type: ignore[arg-type]
        self._check_cost(request)
        state = self._refilled(request.key, request.now)
        if state.tokens + 1e-12 >= request.cost:
            state.tokens = max(0.0, state.tokens - request.cost)
            return AcquireResult(request.key, True, state.tokens, 0.0)
        wait = (request.cost - state.tokens) / self.config.rate
        return AcquireResult(request.key, False, state.tokens, wait)

    def wait_time(self, key: object, now: object, cost: object = 1) -> float:
        """Seconds until ``cost`` tokens would be available; consumes nothing."""
        request = AcquireRequest(key=key, now=now, cost=cost)  # type: ignore[arg-type]
        self._check_cost(request)
        state = self._refilled(request.key, request.now)
        if state.tokens + 1e-12 >= request.cost:
            return 0.0
        return (request.cost - state.tokens) / self.config.rate

    def snapshot(self, key: object, now: object) -> BucketSnapshot:
        """Return the refilled level of ``key`` at ``now`` without consuming."""
        checked_key = _check_key(key)
        checked_now = _check_time(now)
        state = self._refilled(checked_key, checked_now)
        return BucketSnapshot(
            key=checked_key,
            tokens=state.tokens,
            capacity=self.config.capacity,
            last_updated=state.last_updated,
        )

    def keys(self) -> list[str]:
        """Return the keys that have a bucket, in sorted order."""
        return sorted(self._states)

    def reset(self, key: object) -> bool:
        """Forget ``key``; return ``True`` if it had a bucket."""
        checked_key = _check_key(key)
        return self._states.pop(checked_key, None) is not None


def acquire_batch(
    limiter: MultiKeyTokenBucket,
    records: Iterable[Union[AcquireRequest, Mapping[str, object]]],
) -> list[AcquireResult]:
    """Apply ``records`` to ``limiter`` in input order and return all results.

    Every record is validated before any of them is applied, so a malformed
    record leaves the limiter untouched.  A record is either an
    ``AcquireRequest`` or a mapping with keys ``"key"``, ``"now"`` and an
    optional ``"cost"`` (default 1); any other keys are rejected.
    """
    if not isinstance(limiter, MultiKeyTokenBucket):
        raise TypeError(
            f"limiter must be a MultiKeyTokenBucket, not {type(limiter).__name__}"
        )
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise TypeError("records must be an iterable of requests")

    requests: list[AcquireRequest] = []
    for index, record in enumerate(records):
        if isinstance(record, AcquireRequest):
            requests.append(record)
            continue
        if not isinstance(record, Mapping):
            raise TypeError(
                f"record {index} must be an AcquireRequest or mapping, "
                f"not {type(record).__name__}"
            )
        unknown = set(record) - {"key", "now", "cost"}
        if unknown:
            raise ValueError(f"record {index} has unknown fields: {sorted(map(str, unknown))}")
        if "key" not in record or "now" not in record:
            raise ValueError(f"record {index} must have 'key' and 'now'")
        try:
            requests.append(
                AcquireRequest(
                    key=record["key"],  # type: ignore[arg-type]
                    now=record["now"],  # type: ignore[arg-type]
                    cost=record.get("cost", 1),  # type: ignore[arg-type]
                )
            )
        except (TypeError, ValueError) as exc:
            raise type(exc)(f"record {index}: {exc}") from exc

    # Validate the whole batch against the limiter before applying any of it.
    last_seen: dict[str, float] = {}
    for index, request in enumerate(requests):
        try:
            limiter._check_cost(request)
            known = last_seen.get(request.key)
            if known is None:
                state = limiter._states.get(request.key)
                known = state.last_updated if state is not None else None
            if known is not None and request.now < known:
                raise ValueError(
                    f"time went backwards for key {request.key!r}: "
                    f"{request.now} < {known}"
                )
        except ValueError as exc:
            raise ValueError(f"record {index}: {exc}") from exc
        last_seen[request.key] = request.now

    results: list[AcquireResult] = []
    for request in requests:
        results.append(limiter.try_acquire(request.key, request.now, request.cost))
    return results
