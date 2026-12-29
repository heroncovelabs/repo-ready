"""Deterministic multi-key token bucket rate limiter (variant d29a-191).

Pure standard library.  Every bucket is identified by a non-empty string key
and has:

- a burst ceiling ``capacity`` (maximum tokens it can hold, a positive number);
- a ``refill_per_second`` rate (tokens added per second, zero or more).

A new key starts full.  Time is never read from the clock: callers pass the
current time ``now`` in seconds, so results depend only on the inputs.  Refill
is linear and capped at ``capacity``::

    tokens(now) = min(capacity, tokens_at_last_update + (now - last) * rate)

Time may not go backwards for a key.  :meth:`TokenBucketLimiter.acquire`
spends tokens when enough are available; :meth:`TokenBucketLimiter.wait_time`
estimates how long until a cost could be paid, without changing any state.
:func:`replay_requests` runs a batch of request records in deterministic
``(at, key, input position)`` order.

Invalid input raises :class:`TypeError` for a wrong type and
:class:`ValueError` for a wrong value (including NaN, infinities and integers
too large to represent as floats).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "BucketConfig",
    "Decision",
    "TokenBucketLimiter",
    "replay_requests",
]

_REQUEST_FIELDS = frozenset({"key", "at", "cost"})


def _number(name: str, value: Any) -> float:
    """Return ``value`` as a finite float, rejecting bools and non-numbers."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} is too large to represent as a float") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return result


def _positive(name: str, value: Any) -> float:
    result = _number(name, value)
    if result <= 0:
        raise ValueError(f"{name} must be greater than zero, got {value!r}")
    return result


def _non_negative(name: str, value: Any) -> float:
    result = _number(name, value)
    if result < 0:
        raise ValueError(f"{name} must not be negative, got {value!r}")
    return result


def _key(value: Any) -> str:
    if not isinstance(value, str):
        raise TypeError(f"key must be a str, got {type(value).__name__}")
    if not value:
        raise ValueError("key must not be empty")
    return value


@dataclass(frozen=True)
class BucketConfig:
    """Burst ceiling and refill rate shared by every key of a limiter."""

    capacity: float
    refill_per_second: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "capacity", _positive("capacity", self.capacity))
        object.__setattr__(
            self,
            "refill_per_second",
            _non_negative("refill_per_second", self.refill_per_second),
        )


@dataclass(frozen=True)
class Decision:
    """Outcome of one :meth:`TokenBucketLimiter.acquire` call.

    ``retry_after`` is ``0.0`` when allowed, otherwise the seconds until the
    cost could be paid (``math.inf`` if the bucket never refills).
    """

    key: str
    allowed: bool
    cost: float
    tokens_remaining: float
    retry_after: float


@dataclass(frozen=True)
class _State:
    tokens: float
    updated_at: float


class TokenBucketLimiter:
    """Rate limiter holding one token bucket per key, all with one config."""

    def __init__(self, config: BucketConfig) -> None:
        if not isinstance(config, BucketConfig):
            raise TypeError(
                f"config must be a BucketConfig, got {type(config).__name__}"
            )
        self._config = config
        self._states: dict[str, _State] = {}

    @property
    def config(self) -> BucketConfig:
        return self._config

    def keys(self) -> tuple[str, ...]:
        """Keys that have been used so far, in sorted order."""
        return tuple(sorted(self._states))

    def tokens(self, key: str, now: Any) -> float:
        """Tokens available for ``key`` at ``now``, without changing state."""
        return self._project(_key(key), _number("now", now))[0]

    def wait_time(self, key: str, now: Any, cost: Any = 1) -> float:
        """Seconds from ``now`` until ``cost`` tokens are available for ``key``.

        Returns ``0.0`` if they are already available and ``math.inf`` if the
        bucket never refills.  Does not change state.
        """
        key = _key(key)
        now_f = _number("now", now)
        cost_f = self._cost(cost)
        tokens, _ = self._project(key, now_f)
        return _time_to(tokens, cost_f, self._config.refill_per_second)

    def acquire(self, key: str, now: Any, cost: Any = 1) -> Decision:
        """Try to spend ``cost`` tokens from ``key`` at time ``now``.

        Refill is applied and recorded either way.  The request is allowed
        only if the whole cost is available.
        """
        key = _key(key)
        now_f = _number("now", now)
        cost_f = self._cost(cost)
        tokens, _ = self._project(key, now_f)
        allowed = tokens >= cost_f
        if allowed:
            tokens -= cost_f
            retry_after = 0.0
        else:
            retry_after = _time_to(tokens, cost_f, self._config.refill_per_second)
        self._states[key] = _State(tokens=tokens, updated_at=now_f)
        return Decision(
            key=key,
            allowed=allowed,
            cost=cost_f,
            tokens_remaining=tokens,
            retry_after=retry_after,
        )

    def _cost(self, cost: Any) -> float:
        cost_f = _positive("cost", cost)
        if cost_f > self._config.capacity:
            raise ValueError(
                f"cost {cost!r} exceeds bucket capacity {self._config.capacity!r}"
            )
        return cost_f

    def _project(self, key: str, now: float) -> tuple[float, float]:
        """Return ``(tokens, updated_at)`` for ``key`` refilled up to ``now``."""
        state = self._states.get(key)
        if state is None:
            return self._config.capacity, now
        if now < state.updated_at:
            raise ValueError(
                f"now {now!r} is earlier than last update {state.updated_at!r} "
                f"for key {key!r}"
            )
        elapsed = now - state.updated_at
        refilled = state.tokens + elapsed * self._config.refill_per_second
        return min(self._config.capacity, refilled), now


def _time_to(tokens: float, cost: float, rate: float) -> float:
    if tokens >= cost:
        return 0.0
    if rate == 0:
        return math.inf
    return (cost - tokens) / rate


_RECORD_ERROR = "request record"


def _parse_record(index: int, record: Any) -> tuple[str, float, Any]:
    if not isinstance(record, Mapping):
        raise TypeError(
            f"{_RECORD_ERROR} {index} must be a mapping, got {type(record).__name__}"
        )
    unknown = set(record) - _REQUEST_FIELDS
    if unknown:
        raise ValueError(
            f"{_RECORD_ERROR} {index} has unknown fields: {sorted(map(str, unknown))}"
        )
    for field in ("key", "at"):
        if field not in record:
            raise ValueError(f"{_RECORD_ERROR} {index} is missing {field!r}")
    key = _key(record["key"])
    at = _number("at", record["at"])
    cost = record["cost"] if "cost" in record else 1
    return key, at, cost


def replay_requests(
    config: BucketConfig, requests: Iterable[Mapping[str, Any]]
) -> tuple[Decision, ...]:
    """Run request records through a fresh limiter and return the decisions.

    Each record is a mapping with ``key`` (str), ``at`` (time in seconds) and
    an optional ``cost`` (defaults to 1).  Records are validated before any
    are run, then processed in ``(at, key, input position)`` order, so the
    result does not depend on how the caller ordered equal-time records.
    Decisions are returned in that processing order.
    """
    if not isinstance(config, BucketConfig):
        raise TypeError(f"config must be a BucketConfig, got {type(config).__name__}")
    if isinstance(requests, (str, bytes, Mapping)) or not isinstance(requests, Iterable):
        raise TypeError("requests must be an iterable of mappings")
    parsed = [_parse_record(i, r) for i, r in enumerate(requests)]
    order = sorted(range(len(parsed)), key=lambda i: (parsed[i][1], parsed[i][0], i))
    limiter = TokenBucketLimiter(config)
    decisions: list[Decision] = []
    for i in order:
        key, at, cost = parsed[i]
        decisions.append(limiter.acquire(key, at, cost))
    return tuple(decisions)
