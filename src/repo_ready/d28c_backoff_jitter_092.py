"""Deterministic bounded exponential backoff with seeded decorrelated jitter.

A :class:`BackoffPolicy` describes a retry schedule::

    BackoffPolicy(base_delay=0.5, max_delay=30.0, multiplier=3.0,
                  max_attempts=5, total_timeout=60.0, seed=7)

``compute_backoff_schedule`` produces one :class:`BackoffDelay` per retry using
decorrelated jitter: each delay is drawn uniformly from
``[base_delay, previous_delay * multiplier]`` and capped at ``max_delay``.  The
random source is a private ``random.Random(seed)``, so the same policy always
yields the same schedule.  When ``total_timeout`` is set, the cumulative delay
never exceeds it: the last delay is truncated to the remaining budget and the
schedule stops once the budget is spent.

``policy_from_mapping`` builds a policy from a plain record (for example parsed
JSON) and rejects unknown keys, missing keys and wrongly typed values.  All
validation failures raise :class:`BackoffJitterError` without echoing input
values.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

DECIMALS = 6
_REQUIRED_KEYS = frozenset({"base_delay", "max_delay", "max_attempts"})
_OPTIONAL_KEYS = frozenset({"multiplier", "total_timeout", "seed"})


class BackoffJitterError(ValueError):
    """Raised when a backoff policy or record is invalid."""


@dataclass(frozen=True)
class BackoffPolicy:
    """Validated parameters for a backoff schedule.

    Delays are in seconds.  ``max_attempts`` of ``0`` and ``total_timeout`` of
    ``0`` are valid and produce an empty schedule.
    """

    base_delay: float
    max_delay: float
    max_attempts: int
    multiplier: float = 3.0
    total_timeout: float | None = None
    seed: int = 0

    def __post_init__(self) -> None:
        _require_number("base_delay", self.base_delay)
        _require_number("max_delay", self.max_delay)
        _require_number("multiplier", self.multiplier)
        if self.base_delay <= 0:
            raise BackoffJitterError("base_delay must be positive")
        if self.max_delay < self.base_delay:
            raise BackoffJitterError("max_delay must be >= base_delay")
        if self.multiplier < 1:
            raise BackoffJitterError("multiplier must be >= 1")
        _require_int("max_attempts", self.max_attempts)
        if self.max_attempts < 0:
            raise BackoffJitterError("max_attempts must be >= 0")
        if self.total_timeout is not None:
            _require_number("total_timeout", self.total_timeout)
            if self.total_timeout < 0:
                raise BackoffJitterError("total_timeout must be >= 0")
        _require_int("seed", self.seed)


@dataclass(frozen=True)
class BackoffDelay:
    """One scheduled retry: 1-based ``attempt``, its ``delay`` and the
    cumulative ``elapsed`` delay including this one."""

    attempt: int
    delay: float
    elapsed: float


def compute_backoff_schedule(policy: BackoffPolicy) -> tuple[BackoffDelay, ...]:
    """Return the deterministic retry schedule for ``policy``, ordered by attempt."""
    if not isinstance(policy, BackoffPolicy):
        raise BackoffJitterError("policy must be a BackoffPolicy")
    rng = random.Random(policy.seed)
    budget = math.inf if policy.total_timeout is None else policy.total_timeout
    schedule: list[BackoffDelay] = []
    previous = policy.base_delay
    elapsed = 0.0
    for attempt in range(1, policy.max_attempts + 1):
        remaining = round(budget - elapsed, DECIMALS)
        if remaining <= 0:
            break
        upper = min(policy.max_delay, previous * policy.multiplier)
        drawn = rng.uniform(policy.base_delay, upper)
        previous = drawn
        delay = round(min(drawn, remaining), DECIMALS)
        elapsed = round(elapsed + delay, DECIMALS)
        schedule.append(BackoffDelay(attempt=attempt, delay=delay, elapsed=elapsed))
    return tuple(schedule)


def policy_from_mapping(record: Mapping[str, Any]) -> BackoffPolicy:
    """Build a :class:`BackoffPolicy` from a plain mapping record."""
    if not isinstance(record, Mapping):
        raise BackoffJitterError("record must be a mapping")
    keys = set(record)
    if not all(isinstance(key, str) for key in keys):
        raise BackoffJitterError("record keys must be strings")
    unknown = keys - _REQUIRED_KEYS - _OPTIONAL_KEYS
    if unknown:
        raise BackoffJitterError(f"unknown keys: {', '.join(sorted(unknown))}")
    missing = _REQUIRED_KEYS - keys
    if missing:
        raise BackoffJitterError(f"missing keys: {', '.join(sorted(missing))}")
    return BackoffPolicy(**record)


def _require_number(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BackoffJitterError(f"{name} must be a number")
    if not math.isfinite(value):
        raise BackoffJitterError(f"{name} must be finite")


def _require_int(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise BackoffJitterError(f"{name} must be an integer")
