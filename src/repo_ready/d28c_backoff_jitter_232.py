"""Deterministic bounded exponential backoff with seeded decorrelated jitter.

``compute_schedule`` turns a :class:`BackoffPolicy` into an ordered tuple of
:class:`BackoffDelay` records, one per retry attempt (variant d28c-232).

Each delay uses "decorrelated jitter": it is drawn uniformly from
``[base_delay, previous_delay * multiplier]`` and then capped at
``max_delay``.  The first draw uses ``base_delay`` as the previous delay.
Randomness comes from a private :class:`random.Random` seeded with the policy
seed, so the same policy always yields the same schedule.

When ``total_timeout`` is set, the cumulative delay never exceeds it: the
delay that would cross the budget is shortened to the remaining time and the
schedule ends there.  ``policy_from_mapping`` builds a policy from a loosely
typed record (for example parsed JSON) and rejects unknown or malformed
fields.  Only the standard library is used.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping
from dataclasses import dataclass

__all__ = [
    "BackoffDelay",
    "BackoffJitterError",
    "BackoffPolicy",
    "compute_schedule",
    "policy_from_mapping",
]


class BackoffJitterError(ValueError):
    """Raised when a backoff policy or record is invalid."""


def _require_number(name: str, value: object, *, minimum: float, strict: bool) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BackoffJitterError(f"{name} must be a number, got {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number):
        raise BackoffJitterError(f"{name} must be finite, got {value!r}")
    if number < minimum or (strict and number == minimum):
        relation = ">" if strict else ">="
        raise BackoffJitterError(f"{name} must be {relation} {minimum:g}, got {value!r}")
    return number


def _require_int(name: str, value: object, *, minimum: int | None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise BackoffJitterError(f"{name} must be an integer, got {type(value).__name__}")
    if minimum is not None and value < minimum:
        raise BackoffJitterError(f"{name} must be >= {minimum}, got {value!r}")
    return value


@dataclass(frozen=True)
class BackoffPolicy:
    """Validated parameters for a backoff schedule; delays are in seconds."""

    base_delay: float
    max_delay: float
    max_attempts: int
    multiplier: float = 3.0
    total_timeout: float | None = None
    seed: int = 0

    def __post_init__(self) -> None:
        base = _require_number("base_delay", self.base_delay, minimum=0.0, strict=True)
        cap = _require_number("max_delay", self.max_delay, minimum=0.0, strict=True)
        if cap < base:
            raise BackoffJitterError(f"max_delay ({cap:g}) must be >= base_delay ({base:g})")
        multiplier = _require_number("multiplier", self.multiplier, minimum=1.0, strict=False)
        _require_int("max_attempts", self.max_attempts, minimum=0)
        _require_int("seed", self.seed, minimum=None)
        timeout = self.total_timeout
        if timeout is not None:
            timeout = _require_number("total_timeout", timeout, minimum=0.0, strict=False)
        object.__setattr__(self, "base_delay", base)
        object.__setattr__(self, "max_delay", cap)
        object.__setattr__(self, "multiplier", multiplier)
        object.__setattr__(self, "total_timeout", timeout)


@dataclass(frozen=True)
class BackoffDelay:
    """One scheduled wait: ``delay`` before retry ``attempt`` (1-based)."""

    attempt: int
    delay: float
    cumulative: float


_FIELDS = ("base_delay", "max_delay", "max_attempts", "multiplier", "total_timeout", "seed")
_REQUIRED = ("base_delay", "max_delay", "max_attempts")


def policy_from_mapping(record: Mapping[str, object]) -> BackoffPolicy:
    """Build a :class:`BackoffPolicy` from ``record``, rejecting malformed input."""
    if not isinstance(record, Mapping):
        raise BackoffJitterError(f"record must be a mapping, got {type(record).__name__}")
    unknown = sorted(str(key) for key in record if key not in _FIELDS)
    if unknown:
        raise BackoffJitterError(f"unknown field(s): {', '.join(unknown)}")
    missing = [key for key in _REQUIRED if key not in record]
    if missing:
        raise BackoffJitterError(f"missing required field(s): {', '.join(missing)}")
    return BackoffPolicy(**{str(key): value for key, value in record.items()})


def compute_schedule(policy: BackoffPolicy) -> tuple[BackoffDelay, ...]:
    """Return the deterministic delay schedule for ``policy``, ordered by attempt."""
    if not isinstance(policy, BackoffPolicy):
        raise BackoffJitterError(f"policy must be a BackoffPolicy, got {type(policy).__name__}")
    rng = random.Random(policy.seed)
    schedule: list[BackoffDelay] = []
    previous = policy.base_delay
    cumulative = 0.0
    for attempt in range(1, policy.max_attempts + 1):
        upper = min(policy.max_delay, previous * policy.multiplier)
        delay = min(policy.max_delay, rng.uniform(policy.base_delay, upper))
        if policy.total_timeout is not None:
            remaining = policy.total_timeout - cumulative
            if remaining <= 0.0:
                break
            if delay >= remaining:
                schedule.append(BackoffDelay(attempt, remaining, policy.total_timeout))
                break
        cumulative += delay
        schedule.append(BackoffDelay(attempt, delay, cumulative))
        previous = delay
    return tuple(schedule)
