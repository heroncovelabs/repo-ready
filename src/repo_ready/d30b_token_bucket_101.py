"""Deterministic multi-key token bucket rate limiter (variant d30b-101).

Time is never read from the wall clock: every operation takes an explicit
``now`` in seconds, so results depend only on the arguments.

Each key has a policy with a refill ``rate_per_s`` (tokens added per second)
and a ``burst`` ceiling (maximum tokens a bucket can hold).  A new bucket
starts full.  Refill is ``min(burst, tokens + elapsed * rate_per_s)``.

Policies may be given as :class:`BucketPolicy` objects or as mappings of the
form ``{"key": "api", "rate_per_s": 2.0, "burst": 10}``; mappings must contain
exactly those three fields.

Errors:
    * ``TypeError`` for a value of the wrong type (including ``bool`` where a
      number is expected),
    * ``ValueError`` for a value of the right type that is out of range,
      non-finite, malformed or non-monotonic in time,
    * ``KeyError`` when a limiter is asked about a key it does not know.

Error messages name the offending field but never echo input values.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "AcquireResult",
    "BucketPolicy",
    "BucketState",
    "MultiKeyLimiter",
    "acquire",
    "new_bucket",
    "policy_from_mapping",
    "refill",
    "wait_time",
]

MAX_KEY_LENGTH = 128
_KEY_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/-]*")
_POLICY_FIELDS = frozenset({"key", "rate_per_s", "burst"})


@dataclass(frozen=True)
class BucketPolicy:
    """Refill rate and burst ceiling for one key."""

    key: str
    rate_per_s: float
    burst: float

    def __post_init__(self) -> None:
        _check_key(self.key)
        rate = _check_positive(self.rate_per_s, "rate_per_s")
        burst = _check_positive(self.burst, "burst")
        if burst < 1:
            raise ValueError("burst must be at least 1")
        object.__setattr__(self, "rate_per_s", rate)
        object.__setattr__(self, "burst", burst)


@dataclass(frozen=True)
class BucketState:
    """Token count of one bucket as of ``updated_at`` seconds."""

    key: str
    tokens: float
    updated_at: float

    def __post_init__(self) -> None:
        _check_key(self.key)
        tokens = _check_non_negative(self.tokens, "tokens")
        stamp = _check_non_negative(self.updated_at, "updated_at")
        object.__setattr__(self, "tokens", tokens)
        object.__setattr__(self, "updated_at", stamp)


@dataclass(frozen=True)
class AcquireResult:
    """Outcome of one acquire attempt.

    ``wait_s`` is 0.0 when allowed, otherwise the seconds until ``cost``
    tokens are available at the policy's refill rate.
    """

    key: str
    allowed: bool
    cost: float
    tokens_after: float
    wait_s: float


def _check_key(value: Any) -> None:
    if type(value) is not str:
        raise TypeError("key must be a str")
    if len(value) > MAX_KEY_LENGTH or not _KEY_PATTERN.fullmatch(value):
        raise ValueError(
            "key must be 1-%d characters of letters, digits, '.', '_', ':', '/' or '-'"
            " and start with a letter or digit" % MAX_KEY_LENGTH
        )


def _as_finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    if isinstance(value, int):
        try:
            return float(value)
        except OverflowError:
            raise ValueError(f"{name} must be finite") from None
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return float(value)


def _check_positive(value: Any, name: str) -> float:
    number = _as_finite_float(value, name)
    if number <= 0:
        raise ValueError(f"{name} must be greater than zero")
    return number


def _check_non_negative(value: Any, name: str) -> float:
    number = _as_finite_float(value, name)
    if number < 0:
        raise ValueError(f"{name} must not be negative")
    return number


def policy_from_mapping(record: Any) -> BucketPolicy:
    """Build a :class:`BucketPolicy` from a mapping with exactly the policy fields."""
    if not isinstance(record, Mapping):
        raise TypeError("policy record must be a mapping")
    fields = set(record.keys())
    if fields != _POLICY_FIELDS:
        missing = sorted(_POLICY_FIELDS - fields, key=str)
        unknown = len(fields - _POLICY_FIELDS)
        if missing:
            raise ValueError("policy record is missing field(s): " + ", ".join(missing))
        raise ValueError(f"policy record has {unknown} unknown field(s)")
    return BucketPolicy(
        key=record["key"],
        rate_per_s=record["rate_per_s"],
        burst=record["burst"],
    )


def _as_policy(value: Any) -> BucketPolicy:
    if isinstance(value, BucketPolicy):
        return value
    if isinstance(value, Mapping):
        return policy_from_mapping(value)
    raise TypeError("policy must be a BucketPolicy or a mapping")


def new_bucket(policy: BucketPolicy, now: Any) -> BucketState:
    """Return a full bucket for ``policy`` as of ``now``."""
    _check_policy(policy)
    stamp = _check_non_negative(now, "now")
    return BucketState(key=policy.key, tokens=float(policy.burst), updated_at=stamp)


def _check_policy(policy: Any) -> None:
    if not isinstance(policy, BucketPolicy):
        raise TypeError("policy must be a BucketPolicy")


def _check_state(state: Any) -> None:
    if not isinstance(state, BucketState):
        raise TypeError("state must be a BucketState")


def refill(policy: BucketPolicy, state: BucketState, now: Any) -> BucketState:
    """Return ``state`` refilled up to time ``now``, capped at the burst ceiling.

    Raises ValueError if ``now`` is earlier than ``state.updated_at`` or if the
    state's key differs from the policy's key, and TypeError for wrong types.
    """
    _check_policy(policy)
    _check_state(state)
    stamp = _check_non_negative(now, "now")
    if state.key != policy.key:
        raise ValueError("state and policy keys differ")
    if stamp < state.updated_at:
        raise ValueError("now must not be earlier than the state's updated_at")
    elapsed = stamp - state.updated_at
    tokens = min(float(policy.burst), state.tokens + elapsed * policy.rate_per_s)
    return BucketState(key=state.key, tokens=tokens, updated_at=stamp)


def _check_cost(policy: BucketPolicy, cost: Any) -> float:
    value = _check_positive(cost, "cost")
    if value > policy.burst:
        raise ValueError("cost must not exceed the burst ceiling")
    return value


def wait_time(policy: BucketPolicy, state: BucketState, now: Any, cost: Any = 1) -> float:
    """Seconds from ``now`` until ``cost`` tokens are available (0.0 if already available)."""
    _check_policy(policy)
    _check_state(state)
    value = _check_cost(policy, cost)
    refilled = refill(policy, state, now)
    deficit = value - refilled.tokens
    if deficit <= 0:
        return 0.0
    return deficit / policy.rate_per_s


def acquire(
    policy: BucketPolicy, state: BucketState, now: Any, cost: Any = 1
) -> tuple[AcquireResult, BucketState]:
    """Try to take ``cost`` tokens at time ``now``.

    Returns the result and the new bucket state.  A denied attempt does not
    consume tokens but still advances the refill clock.
    """
    _check_policy(policy)
    _check_state(state)
    value = _check_cost(policy, cost)
    refilled = refill(policy, state, now)
    if refilled.tokens >= value:
        remaining = refilled.tokens - value
        new_state = BucketState(key=state.key, tokens=remaining, updated_at=refilled.updated_at)
        result = AcquireResult(
            key=state.key, allowed=True, cost=value, tokens_after=remaining, wait_s=0.0
        )
        return result, new_state
    wait = (value - refilled.tokens) / policy.rate_per_s
    result = AcquireResult(
        key=state.key,
        allowed=False,
        cost=value,
        tokens_after=refilled.tokens,
        wait_s=wait,
    )
    return result, refilled


class MultiKeyLimiter:
    """Token buckets for several keys, all created full at ``now``.

    ``policies`` is an iterable of :class:`BucketPolicy` objects or policy
    mappings.  Duplicate keys raise ValueError.  Methods accept a key and a
    ``now``; unknown keys raise KeyError.  :meth:`snapshot` lists buckets sorted
    by key so output does not depend on construction order.
    """

    def __init__(self, policies: Iterable[Any], now: Any = 0) -> None:
        if isinstance(policies, (str, bytes, Mapping)) or not isinstance(policies, Iterable):
            raise TypeError("policies must be an iterable of policies")
        stamp = _check_non_negative(now, "now")
        self._policies: dict[str, BucketPolicy] = {}
        self._states: dict[str, BucketState] = {}
        for item in policies:
            policy = _as_policy(item)
            if policy.key in self._policies:
                raise ValueError("duplicate policy key")
            self._policies[policy.key] = policy
            self._states[policy.key] = new_bucket(policy, stamp)

    def __len__(self) -> int:
        return len(self._policies)

    def __contains__(self, key: object) -> bool:
        return type(key) is str and key in self._policies

    def _lookup(self, key: Any) -> BucketPolicy:
        _check_key(key)
        if key not in self._policies:
            raise KeyError(key)
        return self._policies[key]

    def acquire(self, key: str, now: Any, cost: Any = 1) -> AcquireResult:
        """Attempt to take ``cost`` tokens from ``key`` at time ``now``."""
        policy = self._lookup(key)
        result, self._states[key] = acquire(policy, self._states[key], now, cost)
        return result

    def estimate_wait(self, key: str, now: Any, cost: Any = 1) -> float:
        """Seconds until ``cost`` tokens would be available for ``key``; does not consume."""
        policy = self._lookup(key)
        return wait_time(policy, self._states[key], now, cost)

    def snapshot(self, now: Any) -> tuple[BucketState, ...]:
        """Refilled states for every key as of ``now``, sorted by key. Does not consume."""
        stamp = _check_non_negative(now, "now")
        return tuple(
            refill(self._policies[key], self._states[key], stamp)
            for key in sorted(self._policies)
        )
