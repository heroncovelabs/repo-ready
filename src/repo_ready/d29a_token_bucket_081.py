"""Deterministic multi-key token bucket rate limiter (variant d29a-081).

Each key owns an independent bucket.  A bucket starts full at its burst
ceiling and refills continuously at ``rate_per_s`` tokens per second, never
holding more than ``burst`` tokens.  Time is supplied by the caller as a
finite, non-negative number of seconds, so the limiter never reads a clock
and identical call sequences always produce identical results.

Policies are described by :class:`TokenBucketPolicy`.  Per-key policy
overrides can be parsed from plain records with :func:`parse_policy_records`::

    {"key": "api", "rate_per_s": 2.5, "burst": 10}

Errors: wrong types raise :class:`TypeError`; wrong values (out of range,
non-finite, empty, duplicated, time moving backwards for a key) raise
:class:`ValueError`.  Error messages name the offending argument but never
echo the value itself.  Only the standard library is used.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

__all__ = [
    "MAX_BURST",
    "AcquireResult",
    "BucketState",
    "TokenBucketLimiter",
    "TokenBucketPolicy",
    "parse_policy_records",
]

#: Largest burst ceiling or cost accepted; keeps token arithmetic exact.
MAX_BURST = 2**53

_RECORD_KEYS = frozenset({"key", "rate_per_s", "burst"})


def _real(name: str, value: object) -> float:
    """Return ``value`` as a finite float, rejecting bools and non-numbers."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} is out of range") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _count(name: str, value: object, *, minimum: int = 1) -> int:
    """Return ``value`` as an int in ``[minimum, MAX_BURST]``."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < minimum or value > MAX_BURST:
        raise ValueError(f"{name} must be between {minimum} and {MAX_BURST}")
    return value


def _key(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError("key must be a string")
    if not value:
        raise ValueError("key must be a non-empty string")
    return value


def _now(value: object) -> float:
    result = _real("now", value)
    if result < 0:
        raise ValueError("now must be non-negative")
    return result


@dataclass(frozen=True)
class TokenBucketPolicy:
    """Refill rate and burst ceiling shared by the buckets it applies to.

    ``rate_per_s`` is the refill speed in tokens per second (finite, > 0).
    ``burst`` is the maximum number of tokens a bucket may hold, which is also
    its starting level (integer, 1 to :data:`MAX_BURST`).
    """

    rate_per_s: float
    burst: int

    def __post_init__(self) -> None:
        rate = _real("rate_per_s", self.rate_per_s)
        if rate <= 0:
            raise ValueError("rate_per_s must be greater than zero")
        burst = _count("burst", self.burst)
        object.__setattr__(self, "rate_per_s", rate)
        object.__setattr__(self, "burst", burst)


@dataclass(frozen=True)
class BucketState:
    """Stored level of one bucket: ``tokens`` as of time ``updated_at``."""

    tokens: float
    updated_at: float


@dataclass(frozen=True)
class AcquireResult:
    """Outcome of :meth:`TokenBucketLimiter.try_acquire`.

    ``remaining`` is the token level after the call (refilled to ``now``).
    ``retry_after_s`` is 0.0 when allowed, otherwise the seconds until enough
    tokens exist for the requested cost.
    """

    key: str
    allowed: bool
    cost: int
    remaining: float
    retry_after_s: float


def _policy(value: object) -> TokenBucketPolicy:
    if not isinstance(value, TokenBucketPolicy):
        raise TypeError("policy must be a TokenBucketPolicy")
    return value


def parse_policy_records(
    records: Sequence[Mapping[str, Any]],
) -> dict[str, TokenBucketPolicy]:
    """Build per-key policies from ``{"key", "rate_per_s", "burst"}`` records.

    Records must be a sequence of mappings with exactly those three keys.
    Duplicate keys are rejected.  The result is a dict whose keys are inserted
    in sorted order, so iteration order is deterministic.
    """
    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        raise TypeError("records must be a sequence of mappings")
    parsed: dict[str, TokenBucketPolicy] = {}
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(f"record {index} must be a mapping")
        if set(record.keys()) != _RECORD_KEYS:
            raise ValueError(
                f"record {index} must have exactly the keys "
                "'key', 'rate_per_s' and 'burst'"
            )
        key = _key(record["key"])
        if key in parsed:
            raise ValueError(f"record {index} duplicates an earlier key")
        try:
            parsed[key] = TokenBucketPolicy(
                rate_per_s=record["rate_per_s"], burst=record["burst"]
            )
        except (TypeError, ValueError) as exc:
            raise type(exc)(f"record {index}: {exc}") from None
    return {key: parsed[key] for key in sorted(parsed)}


@dataclass
class TokenBucketLimiter:
    """Rate limiter holding one :class:`BucketState` per key.

    ``default_policy`` applies to every key without an entry in ``overrides``.
    ``overrides`` maps key strings to :class:`TokenBucketPolicy` values and may
    be omitted (``None``); an empty mapping is accepted as "no overrides".
    """

    default_policy: TokenBucketPolicy
    overrides: Mapping[str, TokenBucketPolicy] | None = None
    _policies: dict[str, TokenBucketPolicy] = field(
        init=False, repr=False, default_factory=dict
    )
    _states: dict[str, BucketState] = field(
        init=False, repr=False, default_factory=dict
    )

    def __post_init__(self) -> None:
        _policy(self.default_policy)
        if self.overrides is not None:
            if not isinstance(self.overrides, Mapping):
                raise TypeError("overrides must be a mapping or None")
            keys = sorted(_key(key) for key in self.overrides)
            for key in keys:
                self._policies[key] = _policy(self.overrides[key])

    def policy_for(self, key: str) -> TokenBucketPolicy:
        """Return the policy that governs ``key``."""
        return self._policies.get(_key(key), self.default_policy)

    def keys(self) -> tuple[str, ...]:
        """Return the keys that currently have stored bucket state, sorted."""
        return tuple(sorted(self._states))

    def state(self, key: str) -> BucketState | None:
        """Return the stored state for ``key`` without refilling it."""
        return self._states.get(_key(key))

    def snapshot(self) -> Mapping[str, BucketState]:
        """Return a read-only copy of all stored states, keyed in sorted order."""
        return MappingProxyType({k: self._states[k] for k in self.keys()})

    def _level(self, key: str, policy: TokenBucketPolicy, now: float) -> tuple[float, float]:
        """Return ``(tokens, now)`` for ``key`` refilled to ``now``.

        Raises ValueError if ``now`` is earlier than the key's last update.
        """
        state = self._states.get(key)
        if state is None:
            return float(policy.burst), now
        if now < state.updated_at:
            raise ValueError("now must not be earlier than the last update for key")
        refilled = state.tokens + (now - state.updated_at) * policy.rate_per_s
        return min(float(policy.burst), refilled), now

    def peek(self, key: str, now: float) -> float:
        """Return the tokens ``key`` would hold at ``now``; does not mutate."""
        key = _key(key)
        now = _now(now)
        tokens, _ = self._level(key, self.policy_for(key), now)
        return tokens

    def wait_time(self, key: str, now: float, cost: int = 1) -> float:
        """Seconds from ``now`` until ``cost`` tokens are available; no mutation."""
        key = _key(key)
        now = _now(now)
        policy = self.policy_for(key)
        cost = _count("cost", cost)
        if cost > policy.burst:
            raise ValueError("cost must not exceed the burst ceiling")
        tokens, _ = self._level(key, policy, now)
        return _wait(tokens, cost, policy)

    def try_acquire(self, key: str, now: float, cost: int = 1) -> AcquireResult:
        """Take ``cost`` tokens from ``key`` at ``now`` if available.

        On success the bucket is debited.  On failure nothing is debited, the
        refilled level is stored, and ``retry_after_s`` says how long to wait.
        """
        key = _key(key)
        now = _now(now)
        policy = self.policy_for(key)
        cost = _count("cost", cost)
        if cost > policy.burst:
            raise ValueError("cost must not exceed the burst ceiling")
        tokens, stamp = self._level(key, policy, now)
        if tokens >= cost:
            remaining = tokens - cost
            self._states[key] = BucketState(tokens=remaining, updated_at=stamp)
            return AcquireResult(key, True, cost, remaining, 0.0)
        self._states[key] = BucketState(tokens=tokens, updated_at=stamp)
        return AcquireResult(key, False, cost, tokens, _wait(tokens, cost, policy))


def _wait(tokens: float, cost: int, policy: TokenBucketPolicy) -> float:
    if tokens >= cost:
        return 0.0
    return (cost - tokens) / policy.rate_per_s
